"""Streamlit frontend for the Agentic RAG chatbot."""

import os
import traceback
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

st.set_page_config(page_title="Agentic RAG Chatbot", page_icon="🧠", layout="centered")

# On Streamlit Cloud keys live in st.secrets; expose them as env vars for the backend.
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, str):
            os.environ.setdefault(_key, _value)
except Exception:
    pass  # no secrets file locally: .env is used instead

try:
    with st.spinner("Starting up…"):
        import langgraph_rag_backend as backend
except RuntimeError as e:
    st.error(f"**Setup needed:** {e}")
    st.stop()
except Exception as e:
    st.error("The app failed to start. Details below.")
    st.exception(e)
    st.stop()


# --------------------------------------------------------------------------- #
# Tool display info: name -> (icon, what it's doing, short label)
# --------------------------------------------------------------------------- #
TOOL_INFO = {
    "rag_tool": ("📄", "Searching your PDF", "PDF search"),
    "tavily_search_results_json": ("🌐", "Searching the web", "Web search"),
    "wikipedia": ("📚", "Looking it up on Wikipedia", "Wikipedia"),
    "read_webpage": ("🔗", "Reading the web page", "Web page reader"),
    "get_stock_price": ("📈", "Fetching the stock price", "Stock price"),
}


def tool_info(name: str):
    return TOOL_INFO.get(name, ("🔧", f"Using {name}", name))


def as_text(content) -> str:
    """Message content can be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content or "")


def md(text: str) -> str:
    # Streamlit renders $...$ as LaTeX, which garbles prices like "$150 to $200"
    return text.replace("$", "\\$")


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def init_state():
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("messages", [])  # [{role, content, tools}]
    st.session_state.setdefault("ingested", {})  # thread_id -> uploaded file signature
    st.session_state.setdefault("pending_prompt", None)


def to_display(messages) -> list:
    """Convert LangGraph messages into chat bubbles, attaching the tools used for each answer."""
    out, tools = [], []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": as_text(m.content), "tools": []})
            tools = []
        elif isinstance(m, ToolMessage):
            tools.append({"name": m.name or "tool", "output": as_text(m.content)})
        elif isinstance(m, AIMessage) and as_text(m.content).strip() and not m.tool_calls:
            out.append({"role": "assistant", "content": as_text(m.content), "tools": tools})
            tools = []
    return out


def new_chat():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


def open_chat(thread_id: str):
    st.session_state.thread_id = thread_id
    st.session_state.messages = to_display(backend.load_messages(thread_id))


def delete_chat(thread_id: str):
    backend.delete_thread(thread_id)
    st.session_state.ingested.pop(thread_id, None)
    new_chat()
    st.toast("Chat deleted", icon="🗑️")


def ask(prompt: str):
    st.session_state.pending_prompt = prompt


init_state()
thread_id = st.session_state.thread_id

st.markdown(
    """
    <style>
    /* the open chat is a disabled button in the sidebar: highlight it instead of greying it out */
    section[data-testid="stSidebar"] button:disabled {
        opacity: 1;
        color: inherit;
        font-weight: 600;
        border-color: #7C5CFF;
        background: rgba(124, 92, 255, 0.12);
        cursor: default;
    }
    section[data-testid="stSidebar"] button p {
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("🧠 Agentic RAG")
    st.caption("Chat with your PDFs, search the web and Wikipedia, read links, check stocks.")
    st.button("➕ New chat", on_click=new_chat, width="stretch", type="primary")

    # ---- Document for this chat ----
    st.subheader("📄 Document")
    doc_box = st.container()
    uploaded = st.file_uploader(
        "Upload a PDF for this chat",
        type=["pdf"],
        key=f"uploader_{thread_id}",  # new uploader per chat, so a PDF never leaks into another chat
        help="Each chat has its own PDF. Uploading again replaces it.",
    )
    if uploaded is not None:
        signature = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.ingested.get(thread_id) != signature:
            with st.spinner(f"Reading and indexing {uploaded.name}…"):
                try:
                    info = backend.ingest_pdf(uploaded.getvalue(), thread_id=thread_id, filename=uploaded.name)
                    st.session_state.ingested[thread_id] = signature
                    st.toast(f"{info['filename']} is ready ({info['pages']} pages)", icon="✅")
                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    traceback.print_exc()
                    st.error(f"Couldn't process this PDF: {e}")

    doc = backend.thread_document(thread_id)
    with doc_box:
        if doc:
            details = " · ".join(
                part for part in (
                    f"{doc['pages']} pages" if doc.get("pages") else None,
                    f"{doc['chunks']} chunks" if doc.get("chunks") else None,
                ) if part
            )
            st.success(f"**{doc['filename']}**" + (f"  \n{details}" if details else ""), icon="📎")
        else:
            st.caption("No PDF in this chat yet. Upload one to ask questions about it.")

    # ---- Chat history ----
    st.subheader("💬 Chats")
    threads = backend.list_threads()
    if not threads:
        st.caption("Your conversations will appear here.")
    for t in threads:
        active = t["thread_id"] == thread_id
        st.button(
            t["title"],
            key=f"thread_{t['thread_id']}",
            on_click=open_chat,
            args=(t["thread_id"],),
            width="stretch",
            type="primary" if active else "secondary",
            disabled=active,
        )

    if st.session_state.messages or doc:
        with st.popover("🗑️ Delete this chat", width="stretch"):
            st.write("This deletes the messages and the PDF for this chat. It can't be undone.")
            st.button("Delete", type="primary", on_click=delete_chat, args=(thread_id,), width="stretch")

    # ---- Tools ----
    with st.expander("🛠️ Available tools"):
        for name in ("rag_tool", "tavily_search_results_json", "wikipedia", "read_webpage", "get_stock_price"):
            icon, _, label = tool_info(name)
            if name in backend.TOOL_NAMES:
                st.markdown(f"{icon} {label}")
            else:
                key = "TAVILY_API_KEY" if name.startswith("tavily") else "ALPHA_VANTAGE_API_KEY"
                st.markdown(f"~~{icon} {label}~~  \n<small>Set `{key}` to enable</small>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Chat area
# --------------------------------------------------------------------------- #
def render_tools(tools: list):
    if not tools:
        return
    labels = list(dict.fromkeys(tool_info(t["name"])[2] for t in tools))
    with st.expander(f"Sources · {', '.join(labels)}", icon="🔎"):
        for t in tools:
            icon, _, label = tool_info(t["name"])
            st.markdown(f"**{icon} {label}**")
            output = t["output"]
            if t["name"] == "rag_tool":
                for passage in output.split("\n\n---\n\n"):
                    st.text(passage[:1200])
            else:
                st.text(output[:1500] + ("…" if len(output) > 1500 else ""))


def render_message(msg: dict):
    avatar = "🧑" if msg["role"] == "user" else "🧠"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(md(msg["content"]))
        if msg["role"] == "assistant":
            render_tools(msg.get("tools", []))


def stream_reply(prompt: str, config: dict, status, tools_used: list):
    """Yield answer text as it streams, showing which tool is running in `status`."""
    wrote_text, tool_since_text = False, False
    for chunk, meta in backend.chatbot1.stream(
        {"messages": [HumanMessage(content=prompt)]}, config=config, stream_mode="messages"
    ):
        if isinstance(chunk, ToolMessage):
            tools_used.append({"name": chunk.name or "tool", "output": as_text(chunk.content)})
            tool_since_text = True
            status.caption("✍️ Writing the answer…")
            continue
        if not isinstance(chunk, AIMessageChunk) or meta.get("langgraph_node") != "chat_node":
            continue
        for call in chunk.tool_call_chunks or []:
            if call.get("name"):
                icon, doing, _ = tool_info(call["name"])
                status.caption(f"{icon} {doing}…")
        text = as_text(chunk.content)
        if text:
            if wrote_text and tool_since_text:
                yield "\n\n"
            tool_since_text = False
            wrote_text = True
            status.empty()
            yield md(text)


def friendly_error(e: Exception) -> str:
    text = str(e).lower()
    if "rate limit" in text or "429" in text:
        return "The language model is rate-limited right now. Please wait a minute and try again."
    if "api key" in text or "401" in text or "invalid_api_key" in text:
        return "The Groq API key was rejected. Check `GROQ_API_KEY` in your settings."
    if "connection" in text or "timed out" in text:
        return "Couldn't reach the language model. Check your internet connection and try again."
    return "Something went wrong while answering. Please try again or rephrase your question."


messages = st.session_state.messages

# chat_input is pinned to the bottom wherever it's called; read it first so the
# welcome screen can hide as soon as the first question is asked
typed = st.chat_input("Ask about your PDF, or anything else…")
prompt = typed or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if not messages and not prompt:
    st.markdown("## How can I help today?")
    if doc:
        st.markdown(f"Ask anything about **{doc['filename']}**, or about anything else.")
        examples = [
            "Summarize this document",
            "What are the key points?",
            "List the important numbers and dates",
            "Explain the main idea simply",
        ]
    else:
        st.markdown("Upload a PDF in the sidebar to chat with it, or just ask a question.")
        examples = [
            "What's the latest news in AI?",
            "Tell me about the Eiffel Tower",
            "Summarize https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
        ]
        if "get_stock_price" in backend.TOOL_NAMES:
            examples.append("What's Apple's stock price?")
        else:
            examples.append("Who won the last FIFA World Cup?")
    cols = st.columns(2)
    for i, example in enumerate(examples):
        cols[i % 2].button(example, key=f"example_{i}", on_click=ask, args=(example,), width="stretch")

for msg in messages:
    render_message(msg)

if prompt and prompt.strip():
    prompt = prompt.strip()
    is_first = not messages
    messages.append({"role": "user", "content": prompt, "tools": []})
    render_message(messages[-1])

    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},  # groups LangSmith traces by chat
        "run_name": "chat_turn",
    }
    with st.chat_message("assistant", avatar="🧠"):
        status = st.empty()
        status.caption("💭 Thinking…")
        tools_used: list = []
        answered = False
        try:
            answer = st.write_stream(stream_reply(prompt, config, status, tools_used))
            status.empty()
            if not isinstance(answer, str) or not answer.strip():
                # nothing streamed (e.g. provider without streaming): read the saved final answer
                final = to_display(backend.load_messages(thread_id))
                answer = final[-1]["content"] if final and final[-1]["role"] == "assistant" else ""
                if answer:
                    st.markdown(md(answer))
            if answer:
                answer = answer.replace("\\$", "$")
                render_tools(tools_used)
                messages.append({"role": "assistant", "content": answer, "tools": tools_used})
                answered = True
            else:
                st.warning("I couldn't produce an answer for that. Please try rephrasing.")
            backend.touch_thread(thread_id, first_message=prompt if is_first else None)
        except Exception as e:
            status.empty()
            traceback.print_exc()
            st.error(friendly_error(e))
            with st.expander("Error details"):
                st.code(str(e))

    if is_first and answered:
        st.rerun()  # refresh the sidebar so the new chat shows up with its title
