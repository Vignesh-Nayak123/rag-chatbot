"""LangGraph backend for the Agentic RAG chatbot.

- ReAct agent (Groq GPT-OSS 120B) that picks between tools: PDF RAG, web search,
  Wikipedia, web page reader and stock prices.
- Per-thread PDF knowledge base: hybrid retrieval (Chroma dense + BM25 sparse)
  refined by a cross-encoder reranker.
- SQLite checkpointer for persistent chat memory, plus a small `thread_meta`
  table for chat titles and which PDF belongs to which chat.
"""

import ipaddress
import os
import shutil
import socket
import sqlite3
import tempfile
import threading
import time
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# --------------------------------------------------------------------------- #
# Storage locations
# --------------------------------------------------------------------------- #
# Defaults to the project folder locally; on Render DATA_DIR points at the persistent disk.
DATA_DIR = os.getenv("DATA_DIR", ".")
os.makedirs(DATA_DIR, exist_ok=True)
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")
DB_PATH = os.path.join(DATA_DIR, "chatbot.db")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError(
        "GROQ_API_KEY is not set. Add it to your .env file locally, or to the app's "
        "Secrets on Streamlit Cloud / environment variables on Render."
    )

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, max_retries=2)

# --------------------------------------------------------------------------- #
# Lazy-loaded models (loading them at import time crashed small deploy instances)
# --------------------------------------------------------------------------- #
_embeddings = None
_reranker = None
_model_lock = threading.Lock()


def get_embeddings():
    global _embeddings
    with _model_lock:
        if _embeddings is None:
            _embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return _embeddings


def get_reranker():
    global _reranker
    with _model_lock:
        if _reranker is None:
            _reranker = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


# --------------------------------------------------------------------------- #
# Thread metadata (titles, PDF info) in the same SQLite file
# --------------------------------------------------------------------------- #
_db_lock = threading.Lock()
_meta_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_meta_conn.execute(
    """CREATE TABLE IF NOT EXISTS thread_meta (
        thread_id  TEXT PRIMARY KEY,
        title      TEXT,
        pdf_name   TEXT,
        pdf_pages  INTEGER,
        pdf_chunks INTEGER,
        updated_at REAL
    )"""
)
_meta_conn.commit()


def _meta_get(thread_id: str) -> Optional[dict]:
    with _db_lock:
        row = _meta_conn.execute(
            "SELECT thread_id, title, pdf_name, pdf_pages, pdf_chunks, updated_at "
            "FROM thread_meta WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    if not row:
        return None
    keys = ("thread_id", "title", "pdf_name", "pdf_pages", "pdf_chunks", "updated_at")
    return dict(zip(keys, row))


def _meta_upsert(thread_id: str, touch: bool = True, **fields) -> None:
    if touch:
        fields.setdefault("updated_at", time.time())
    cols = ", ".join(fields)
    placeholders = ", ".join("?" for _ in fields)
    updates = ", ".join(f"{c} = excluded.{c}" for c in fields)
    with _db_lock:
        _meta_conn.execute(
            f"INSERT INTO thread_meta (thread_id, {cols}) VALUES (?, {placeholders}) "
            f"ON CONFLICT(thread_id) DO UPDATE SET {updates}",
            (thread_id, *fields.values()),
        )
        _meta_conn.commit()


def make_title(text: str, limit: int = 42) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# --------------------------------------------------------------------------- #
# PDF ingestion and per-thread retrievers
# --------------------------------------------------------------------------- #
# key = thread_id, value = reranked hybrid retriever for that thread's PDF
_THREAD_RETRIEVERS: Dict[str, Any] = {}


def _thread_chroma_dir(thread_id: str) -> str:
    return os.path.join(CHROMA_DIR, str(thread_id))


def _build_retriever(vector_store: Chroma, chunks: List[Document]):
    dense = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 10})
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 10
    hybrid = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])
    reranker = CrossEncoderReranker(model=get_reranker(), top_n=4)
    return ContextualCompressionRetriever(base_retriever=hybrid, base_compressor=reranker)


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """Chunk, embed and index a PDF for one chat thread (replaces any earlier PDF)."""
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    thread_id = str(thread_id)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        try:
            docs = PDFPlumberLoader(temp_path).load()
        except Exception as e:
            raise ValueError(f"Could not read this PDF ({e}). Is it a valid, unencrypted PDF?") from e

        docs = [d for d in docs if d.page_content and d.page_content.strip()]
        if not docs:
            raise ValueError(
                "No text found in this PDF. It may be a scanned image; "
                "try a PDF with selectable text."
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        page_count = len({d.metadata.get("page") for d in docs})

        # Clear any earlier PDF for this thread, otherwise Chroma appends to the old index.
        persist_dir = _thread_chroma_dir(thread_id)
        if os.path.isdir(persist_dir):
            try:
                Chroma(persist_directory=persist_dir, embedding_function=get_embeddings()).delete_collection()
            except Exception:
                pass

        vector_store = Chroma.from_documents(chunks, get_embeddings(), persist_directory=persist_dir)
        _THREAD_RETRIEVERS[thread_id] = _build_retriever(vector_store, chunks)

        name = filename or "Uploaded PDF"
        _meta_upsert(thread_id, pdf_name=name, pdf_pages=page_count, pdf_chunks=len(chunks))
        return {"filename": name, "pages": page_count, "chunks": len(chunks)}
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


def _get_retriever(thread_id: Optional[str]):
    """Return the thread's retriever, rebuilding it from the saved Chroma index after a restart."""
    if not thread_id:
        return None
    thread_id = str(thread_id)
    if thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]

    persist_dir = _thread_chroma_dir(thread_id)
    if not os.path.isdir(persist_dir):
        return None
    try:
        vector_store = Chroma(persist_directory=persist_dir, embedding_function=get_embeddings())
        data = vector_store.get(include=["documents", "metadatas"])
    except Exception:
        return None
    if not data.get("documents"):
        return None

    chunks = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    retriever = _build_retriever(vector_store, chunks)
    _THREAD_RETRIEVERS[thread_id] = retriever
    return retriever


def thread_document(thread_id: str) -> Optional[dict]:
    """PDF info for a thread ({filename, pages, chunks}) or None if it has no PDF."""
    thread_id = str(thread_id)
    meta = _meta_get(thread_id)
    if meta and meta.get("pdf_name"):
        return {"filename": meta["pdf_name"], "pages": meta["pdf_pages"], "chunks": meta["pdf_chunks"]}
    persist_dir = _thread_chroma_dir(thread_id)
    if os.path.isfile(os.path.join(persist_dir, "chroma.sqlite3")):
        # PDF indexed before metadata was tracked (the folder can also be a locked leftover
        # of a deleted chat on Windows, so check the index really has content)
        try:
            count = Chroma(persist_directory=persist_dir)._collection.count()
        except Exception:
            count = 0
        if count:
            _meta_upsert(thread_id, touch=False, pdf_name="Uploaded PDF", pdf_chunks=count)
            return {"filename": "Uploaded PDF", "pages": None, "chunks": count}
    return None


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool
def rag_tool(query: str, config: RunnableConfig) -> str:
    """Search the PDF the user uploaded in this chat and return the most relevant passages
    (with page numbers). Use for any question about the uploaded document."""
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return "Error: No document is uploaded in this chat. Ask the user to upload a PDF first."

    results = retriever.invoke(query)
    if not results:
        return "No relevant passages found in the document."
    parts = []
    for doc in results:
        page = doc.metadata.get("page")
        label = f"[Page {int(page) + 1}]" if isinstance(page, (int, float)) else "[Passage]"
        parts.append(f"{label}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


@tool
def get_stock_price(symbol: str) -> str:
    """Fetch the latest stock quote for a ticker symbol (e.g. 'AAPL', 'TSLA', 'RELIANCE.BSE')."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    try:
        r = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol.strip().upper(), "apikey": api_key},
            timeout=10,
        )
        data = r.json()
    except Exception as e:
        return f"Error: could not reach the stock price service ({e})."

    quote = data.get("Global Quote") or {}
    if not quote:
        msg = data.get("Note") or data.get("Information") or data.get("Error Message")
        return f"Error: no quote found for '{symbol}'." + (f" Service said: {msg}" if msg else "")
    fields = {
        "symbol": "01. symbol", "price": "05. price", "change": "09. change",
        "change_percent": "10. change percent", "open": "02. open", "high": "03. high",
        "low": "04. low", "volume": "06. volume", "latest_trading_day": "07. latest trading day",
    }
    return "\n".join(f"{k}: {quote.get(v)}" for k, v in fields.items() if quote.get(v))


def _is_public_host(hostname: Optional[str]) -> bool:
    if not hostname:
        return False
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


@tool
def read_webpage(url: str) -> str:
    """Read the text of one specific web page from its URL so it can be summarized or questioned.
    Use when the user shares a link (article, blog post, documentation, GitHub page)."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if not _is_public_host(parsed.hostname):
        return "Error: only public http/https links can be read."
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:6000] if text else "Error: no readable text found on that page."
    except Exception as e:
        return f"Error: could not read page ({e})"


wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=3000))

tools = [rag_tool, wiki_tool, read_webpage]

if os.getenv("TAVILY_API_KEY"):
    from langchain_community.tools.tavily_search import TavilySearchResults

    tools.append(TavilySearchResults(max_results=5))

if os.getenv("ALPHA_VANTAGE_API_KEY"):
    tools.append(get_stock_price)

TOOL_NAMES = [t.name for t in tools]
model_with_tools = model.bind_tools(tools)


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = (
    "You are a helpful research assistant with tools. If asked which model you are: you run on "
    "OpenAI's open-weight GPT-OSS 120B model, served by Groq, inside a LangGraph agent.\n"
    "Rules for tool use:\n"
    "1. For any question about an uploaded PDF or document, call rag_tool once.\n"
    "2. Treat rag_tool results as the ground truth for that document, even if the subject is unfamiliar. "
    "Do not use web search or Wikipedia to double-check a rag_tool result.\n"
    "3. Use web search or Wikipedia only for general or current knowledge unrelated to the uploaded document.\n"
    "4. Do not call more than one tool for the same question unless it clearly needs two sources.\n"
    "5. After a tool result, answer right away. Do not re-call tools to re-verify.\n"
    "6. If rag_tool returns passages, answer strictly from them and cite page numbers like (p. 3). "
    "Do not invent names, numbers or facts that are not in them.\n"
    "7. Only if rag_tool returns nothing relevant or an error, say the information is not in the document.\n"
    "8. When the user shares a web link, call read_webpage with it and answer from the page.\n"
    "Answer concisely in Markdown. Use bullet points or a small table when it helps readability."
)

MAX_HISTORY_MESSAGES = 40


def chat_node(state: ChatState, config: RunnableConfig):
    # keep the prompt small on long chats; always start the window at a user turn
    history = trim_messages(
        state["messages"],
        max_tokens=MAX_HISTORY_MESSAGES,
        token_counter=len,
        strategy="last",
        start_on="human",
        allow_partial=False,
    )
    response = model_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT), *history], config=config)
    return {"messages": [response]}


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

checkpointer = SqliteSaver(conn=sqlite3.connect(database=DB_PATH, check_same_thread=False))
checkpointer.setup()
chatbot1 = graph.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------- #
# Helpers used by the frontend
# --------------------------------------------------------------------------- #
def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": str(thread_id)}}


def load_messages(thread_id: str) -> List[BaseMessage]:
    state = chatbot1.get_state(config=_config(thread_id))
    return state.values.get("messages", []) if state and state.values else []


def touch_thread(thread_id: str, first_message: Optional[str] = None) -> None:
    """Mark a thread as recently used; set its title from the first message if it has none."""
    thread_id = str(thread_id)
    meta = _meta_get(thread_id)
    if first_message and not (meta and meta.get("title")):
        _meta_upsert(thread_id, title=make_title(first_message))
    else:
        _meta_upsert(thread_id)


def list_threads() -> List[dict]:
    """All chats that have messages, most recent first: [{thread_id, title, updated_at}]."""
    with _db_lock:
        ids = [r[0] for r in _meta_conn.execute("SELECT DISTINCT thread_id FROM checkpoints")]
    threads = []
    for tid in ids:
        meta = _meta_get(tid)
        if not meta or not meta.get("title"):
            # older chat without stored metadata: derive title and time from its saved state
            state = chatbot1.get_state(config=_config(tid))
            msgs = state.values.get("messages", []) if state and state.values else []
            first = next((m.content for m in msgs if isinstance(m, HumanMessage)), None)
            if not first:
                continue
            ts = time.time()
            if state.created_at:
                try:
                    from datetime import datetime

                    ts = datetime.fromisoformat(state.created_at).timestamp()
                except ValueError:
                    pass
            _meta_upsert(tid, title=make_title(str(first)), updated_at=ts)
            meta = _meta_get(tid)
        threads.append({"thread_id": tid, "title": meta["title"], "updated_at": meta["updated_at"] or 0})
    threads.sort(key=lambda t: t["updated_at"], reverse=True)
    return threads


def delete_thread(thread_id: str) -> None:
    """Delete a chat's messages, metadata and PDF index."""
    thread_id = str(thread_id)
    # SqliteSaver 2.0.x doesn't implement delete_thread, so remove its rows directly
    with checkpointer.cursor() as cur:
        cur.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
        cur.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
    with _db_lock:
        _meta_conn.execute("DELETE FROM thread_meta WHERE thread_id = ?", (thread_id,))
        _meta_conn.commit()
    _THREAD_RETRIEVERS.pop(thread_id, None)
    persist_dir = _thread_chroma_dir(thread_id)
    if os.path.isdir(persist_dir):
        try:
            Chroma(persist_directory=persist_dir, embedding_function=get_embeddings()).delete_collection()
        except Exception:
            pass
        shutil.rmtree(persist_dir, ignore_errors=True)
