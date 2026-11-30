# Agentic RAG system

**In plain English:** this is a chatbot you can hand a PDF and then question in normal language. Instead of following a fixed script, the AI model decides for itself which "tool" to use for each question: search the uploaded PDF, search the web, look something up on Wikipedia, read a web page you link, or fetch a stock price. When it answers from the PDF it cites page numbers, and a "Sources" panel under each answer shows exactly which text it used. Every conversation keeps its own document and its own history, both of which survive an app restart. Retrieval quality was measured with RAGAS, an open-source evaluation framework that scores whether the right passages were found and whether the answer sticks to them.

An agentic Retrieval-Augmented Generation chatbot that autonomously routes between document retrieval, web search, Wikipedia, live stock prices, and web reader tools — built on **LangGraph**, served through **Groq (GPT-OSS 120B)**, evaluated with **RAGAS**, and traceable with **LangSmith**.

With the cross-encoder reranker on top of hybrid retrieval, a 12-question RAGAS run on a fictional benchmark document scored **Context Precision 1.0** and **Context Recall 1.0**. An earlier 8-question run on a different document, without the reranker, scored Context Precision 0.625. The two runs used different documents, so see [Evaluation](#evaluation) for what this comparison does and does not show.

---

## Highlights

- Hybrid Retrieval — **ChromaDB (dense) + BM25 (sparse)** via LangChain's `EnsembleRetriever`
- **Cross-encoder reranking** (ms-marco-MiniLM-L-6-v2) on top of hybrid retrieval to filter retrieval noise
- LangGraph ReAct agent with autonomous, prompt-governed tool selection
- Per-thread persistent PDF knowledge base with isolated vector stores
- SQLite-based persistent conversational memory
- Streaming responses in Streamlit
- Evaluated end-to-end using **RAGAS** (per-question results committed as CSV files)
- LangSmith tracing, switched on through environment variables

---

# Features

- **Hybrid + Reranked RAG** — Upload a PDF and chat with it using dense + sparse retrieval, refined by a cross-encoder reranker before context reaches the LLM.
- **Autonomous Tool Selection** — The agent decides which tool to invoke based on the query, governed by an explicit tool-use policy in the system prompt (see *Prompt design* below).
- **Web Search** — Real-time web search powered by TAVILY
- **Wikipedia Search** — Retrieve factual information from Wikipedia.
- **Reader Tool** — Fetch and extract readable text from webpages using `requests` and `BeautifulSoup`, allowing the agent to retrieve information directly from a provided URL. Links that resolve to private, loopback or link-local addresses are refused.
- **Live Stock Price Tool** — Retrieve real-time stock prices using Alpha Vantage.
- **Persistent Chat Memory** — SQLite checkpointing preserves conversation history across application restarts.
- **Per-thread PDF Isolation** — Each conversation maintains an independent document index and memory.
- **Resume Previous Conversations** — Continue any previous chat from the sidebar.
- **Streaming Responses** — Token-by-token response generation, with a live status line showing which tool the agent is using.
- **Page-cited Answers + Sources Panel** — PDF answers cite page numbers, and every answer has a collapsible panel showing the passages or tool output it was based on.
- **Chat Management** — Chats are titled from their first question, sorted by recent activity, and can be deleted (messages and PDF index together).
- **PDFs Survive Restarts** — A chat's PDF index is rebuilt from ChromaDB on demand, so old chats keep working with their documents after the app restarts.
- **Observability** — LangSmith tracing for monitoring agent executions, latency, errors, and token usage.

Web search and stock prices are optional: each is only registered when its API key is set, so the agent has 3 tools with just `GROQ_API_KEY` and 5 with all keys.

---

# Architecture

```mermaid
flowchart TD
    U([User]) --> FE[Streamlit frontend<br/>streamlit_rag_frontend.py]
    FE -->|question + thread_id| AG

    subgraph AG[LangGraph ReAct agent]
        CN[chat_node<br/>GPT-OSS 120B on Groq<br/>+ system prompt, last 40 messages]
        TN[ToolNode]
        CN -->|tool call| TN
        TN -->|tool result| CN
    end

    TN --> RAG[rag_tool]
    TN --> WIKI[Wikipedia]
    TN --> READ[read_webpage<br/>public URLs only]
    TN -.->|if TAVILY_API_KEY| WEB[Tavily web search]
    TN -.->|if ALPHA_VANTAGE_API_KEY| STK[get_stock_price]

    RAG --> ENS[EnsembleRetriever 50/50]
    ENS --> BM25[BM25<br/>top 10]
    ENS --> DENSE[Chroma dense<br/>bge-small-en-v1.5, top 10]
    ENS --> RR[Cross-encoder reranker<br/>ms-marco-MiniLM-L-6-v2]
    RR -->|top 4 passages with page numbers| RAG

    DENSE --- CH[(chroma_db/&lt;thread_id&gt;<br/>one index per chat)]
    AG --- DB[(chatbot.db SQLite<br/>checkpoints = chat memory<br/>thread_meta = titles, PDF info)]
    CN -->|streamed answer| FE
```

Dashed edges are optional tools. Both stores live under `DATA_DIR` (the project folder by default, a persistent disk on Render).

---

# Tech Stack

| Component | Technology |
|------------|------------|
| LLM | OpenAI GPT-OSS 120B (via Groq) |
| Agent Framework | LangGraph |
| Frontend | Streamlit |
| Embedding Model | HuggingFace BAAI/bge-small-en-v1.5 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Vector Database | ChromaDB |
| Keyword Retriever | BM25 |
| Hybrid Retriever | LangChain EnsembleRetriever |
| Persistent Memory | SQLite Checkpointer |
| Web Search | Tavily |
| Knowledge Search | Wikipedia |
| Stock API | Alpha Vantage |
| Evaluation | RAGAS |
| Tests / CI | pytest, GitHub Actions |

---

# Project Structure

```
agentic_rag_chatbot/
├── langgraph_rag_backend.py
├── streamlit_rag_frontend.py
├── evaluate_rag.py
├── ragas_results.csv                   # earlier run, no reranker (different document)
├── ragas_results_with_reranker.csv     # reranker run (fictional NimbusStack document)
├── tests/                              # offline unit tests (no API keys, no network)
├── .github/workflows/tests.yml         # CI: runs the tests on every push / PR
├── requirements.txt
├── requirements-test.txt               # the small set of packages the tests need
├── render.yaml                         # Render deployment (persistent disk)
├── .env.example
├── .streamlit/config.toml
├── .gitignore
└── README.md
```

---

# Setup

### Clone Repository

```bash
git clone https://github.com/Vignesh-Nayak123/rag-chatbot.git
cd rag-chatbot
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Copy `.env.example` to `.env` and fill in:

```
GROQ_API_KEY=your_api_key            # required
TAVILY_API_KEY=your_api_key          # optional: enables web search
ALPHA_VANTAGE_API_KEY=your_api_key   # optional: enables the stock price tool
```

Optional tools are switched off automatically when their key is missing; the sidebar's **Available tools** panel shows what is enabled. `.env.example` also lists the optional LangSmith and storage settings.

### Run

```bash
streamlit run streamlit_rag_frontend.py
```

### Test

```bash
pip install -r requirements-test.txt
pytest
```

The tests cover the pure helpers (chat titles, the private-address guard of the web reader, the stock-quote formatting, the page labels on retrieved passages, history trimming). Heavy and networked dependencies are replaced with stubs in `tests/conftest.py`, so the suite needs no API key and runs in a few seconds.

### Deploy

- **Streamlit Community Cloud** — point it at `streamlit_rag_frontend.py`, choose Python 3.13 under *Advanced settings*, and paste the keys above into *Secrets* (`GROQ_API_KEY = "..."`). Storage there is temporary: chats and uploaded PDFs are lost when the app restarts or sleeps.
- **Render** — `render.yaml` sets up a 2 GB instance with a persistent disk, so chats and PDFs are kept.

---

# How It Works

The chatbot follows the **ReAct (Reason + Act)** workflow.

1. The user submits a query.
2. GPT-OSS 120B determines whether a tool is required.
3. If necessary, LangGraph invokes the selected tool.
4. Tool outputs are returned to the model.
5. The model synthesizes the final response and streams it back to the user.

This allows the chatbot to dynamically decide which tool to use without hardcoded routing logic.

---

# Key Design Decisions

### Hybrid Retrieval + Reranking

The retrieval pipeline combines **semantic search (ChromaDB)** with **keyword search (BM25)** via LangChain's `EnsembleRetriever` (10 candidates from each, equal weights), then re-scores the merged candidate set with a **cross-encoder reranker** (cross-encoder/ms-marco-MiniLM-L-6-v2) and passes only the top 4 passages to the LLM. Dense search handles paraphrases; BM25 catches exact names, codes and numbers that embeddings can blur; the cross-encoder reads the question and each passage together, which ranks more precisely than either retriever alone.

### Per-thread Document Isolation

Each conversation maintains an independent ChromaDB vector store (`<DATA_DIR>/chroma_db/{thread_id}`), ensuring uploaded documents remain isolated between conversations. Uploading a new PDF to a chat replaces the old index instead of appending to it.

### Persistent Memory

SQLite checkpointing preserves chat history across application restarts, enabling long-running conversations. Only the last 40 messages are sent to the model, and the window always starts on a user message, so long chats stay within the context limit without cutting a tool call away from its result.

### Streaming Responses

Responses are streamed token-by-token to provide a more responsive user experience.

---

# Prompt design

Tool choice is not hard-coded: the model reads one system prompt (`SYSTEM_PROMPT` in `langgraph_rag_backend.py`) that tells it who it is, gives 8 numbered tool-use rules, and asks for concise Markdown. Each rule exists to stop a specific failure mode of a tool-calling agent:

| # | Rule (quoted from the prompt, abridged) | Why it exists |
|---|---|---|
| 1 | "For any question about an uploaded PDF or document, call rag_tool once." | Sends every document question to the document first, and "once" stops the agent from searching again and again with reworded queries, which costs time and Groq rate limit. |
| 2 | "Treat rag_tool results as the ground truth for that document, even if the subject is unfamiliar. Do not use web search or Wikipedia to double-check…" | A private or fictional document will often disagree with the public web. Without this rule the model tends to "correct" the document with web results. The evaluation document is deliberately fictional to test exactly this. |
| 3 | "Use web search or Wikipedia only for general or current knowledge unrelated to the uploaded document." | Defines the job of the outside-knowledge tools so they do not compete with the PDF. |
| 4 | "Do not call more than one tool for the same question unless it clearly needs two sources." | Keeps latency and API usage down and avoids answers that mix conflicting sources. |
| 5 | "After a tool result, answer right away. Do not re-call tools to re-verify." | Prevents verification loops. Without it an agent can keep calling tools until LangGraph's recursion limit stops it (`evaluate_rag.py` records that case as a failed answer). |
| 6 | "If rag_tool returns passages, answer strictly from them and cite page numbers like (p. 3). Do not invent names, numbers or facts…" | The grounding rule against hallucination. `rag_tool` labels every passage `[Page N]`, which is what makes the page citations possible. |
| 7 | "Only if rag_tool returns nothing relevant or an error, say the information is not in the document." | Gives the model an honest way out when retrieval fails, but only then, so it does not refuse questions the passages can answer. |
| 8 | "When the user shares a web link, call read_webpage with it and answer from the page." | Routes links to the page reader instead of a web search for the URL. |

Two lines sit outside the numbered rules: a model-identity line (so "which model are you?" gets a true answer: GPT-OSS 120B on Groq inside LangGraph) and an output-format line (concise Markdown, bullets or a small table when it helps). The model runs at temperature 0.2 to keep tool choice and wording consistent.

---

# Evaluation

Retrieval and answer quality were scored with **RAGAS**: Faithfulness (is the answer supported by the retrieved passages?), Answer Relevancy (does it address the question?), Context Precision (are the retrieved passages relevant, and ranked first?) and Context Recall (do they contain what the reference answer needs?). Scores run from 0 to 1.

The reranker run used a purpose-built, entirely fictional benchmark document (an invented company, NimbusStack, with invented products and figures), so a correct answer could only come from retrieval and not from the LLM's training data.

## Results

Means over the rows RAGAS was able to score, taken from the committed CSV files:

| Metric | Earlier run, no reranker (`ragas_results.csv`) | Hybrid + reranker (`ragas_results_with_reranker.csv`) |
|---|--:|--:|
| Document | Machine Learning lecture notes | Fictional NimbusStack technical overview |
| Questions | 8 | 12 |
| Faithfulness | 1.0000 (3 of 8 scored) | 0.7917 (12 of 12) |
| Answer Relevancy | 0.7617 (7 of 8 scored) | 0.7961 (12 of 12) |
| Context Precision | 0.6250 (4 of 8 scored) | **1.0000** (12 of 12) |
| Context Recall | 1.0000 (3 of 8 scored) | **1.0000** (12 of 12) |
| Passages per question | 4 to 6 | 4 |

**How to read this:**

- With the reranker, every one of the 12 questions got passages that RAGAS judged relevant and sufficient (Context Precision and Recall both 1.0).
- The two runs used **different documents and different questions**, and the earlier run has many unscored rows. The jump from 0.625 to 1.0 is consistent with the reranker removing noisy passages, but it is not a controlled A/B test.
- Faithfulness fell to 0.79 because of three answers: Q1 named the wrong founder, and Q2 and Q3 said the information was not available even though the right passages had been retrieved. Retrieval was right in those cases; the generation step was not.
- Full per-question results, including the retrieved passages and the answers, are in [`ragas_results.csv`](./ragas_results.csv) and [`ragas_results_with_reranker.csv`](./ragas_results_with_reranker.csv).

## How to reproduce

`evaluate_rag.py` produces the reranker run:

1. Put the benchmark PDF in the project folder as `Nimbustack_Technical_Overview.pdf` (it is not committed to this repository).
2. Install the app dependencies plus the evaluation libraries, which are not in `requirements.txt`: `pip install -r requirements.txt ragas datasets`.
3. Set `GROQ_API_KEY` in `.env`.
4. Run `python evaluate_rag.py`.

The script indexes the PDF once, asks the agent each of the 12 questions (20 seconds apart, retrying on rate limits), then scores the answers with RAGAS using `openai/gpt-oss-20b` on Groq as the judge and the app's own embedding model. It writes `ragas_results_with_reranker.csv`. Scores will vary a little between runs because both the agent and the judge are LLMs.

The earlier no-reranker run (`ragas_results.csv`) came from an earlier version of the code; the current script has no switch to turn the reranker off, so that run cannot be reproduced from this repository.

---

# Limitations

**What the evaluation covers, and what it does not**

- 12 single-fact lookup questions on one short fictional document. It does not test summaries, multi-step questions that need several passages, tables or charts, long documents, or questions whose answer is not in the document.
- Only the PDF path is evaluated. Tool choice (picking web search vs Wikipedia vs the PDF), the web reader and the stock tool have no evaluation.
- Each configuration was run once, with an LLM as judge, so there are no error bars.
- The before/after comparison is not like for like (see above), and the benchmark PDF is not in the repository.

**Dependence on external services**

- Answers need the Groq API (`GROQ_API_KEY`); free-tier rate limits apply, and the app shows a "rate-limited" message when they are hit.
- Web search needs Tavily, stock prices need Alpha Vantage (its free tier allows only a few requests per day), and Wikipedia needs internet access. If a service is down the tool returns an error message and the agent answers without it.
- The embedding model and reranker are downloaded from Hugging Face on first use, so the first PDF upload after a fresh deploy is slow.

**Other limitations**

- One PDF per chat; uploading another replaces it. Scanned PDFs without selectable text are rejected.
- The web reader only sees the page's static HTML (no JavaScript), and only the first 6,000 characters.
- The private-address check in the web reader resolves the host once before fetching; it does not re-check redirects or a second DNS lookup, so it is a basic safeguard, not a complete SSRF defence.

---
## Observability

**LangSmith** is integrated for tracing and monitoring the chatbot's execution flow. LangChain sends traces automatically when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set (see `.env.example`); each chat turn is tagged with its `thread_id` so a conversation's traces can be grouped.

It is used to track:
- Agent and tool executions
- End-to-end latency
- Errors during execution
- Token usage and cost

# Example Queries

| Query | Tool |
|--------|------|
| Who prepared these digital notes? | Hybrid RAG |
| What is the stock price of AAPL? | Stock Tool |
| Latest AI news | Tavily |
| Who is Lionel Messi? | Wikipedia |

---
