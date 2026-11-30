"""Unit tests for the pure helpers in langgraph_rag_backend (no network, no API keys)."""

import socket
import uuid
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import langgraph_rag_backend as backend


# --------------------------------------------------------------------------- #
# make_title
# --------------------------------------------------------------------------- #
def test_make_title_keeps_short_text():
    assert backend.make_title("What is RAG?") == "What is RAG?"


def test_make_title_collapses_whitespace_and_newlines():
    assert backend.make_title("  What   is\n\tRAG?  ") == "What is RAG?"


def test_make_title_truncates_long_text_with_ellipsis():
    title = backend.make_title("a" * 100, limit=42)
    assert len(title) == 42
    assert title.endswith("…")


def test_make_title_text_exactly_at_limit_is_not_truncated():
    assert backend.make_title("b" * 42, limit=42) == "b" * 42


def test_make_title_does_not_leave_a_space_before_the_ellipsis():
    # character 10 of the cut is a space, which should be stripped
    assert backend.make_title("123456789 abcdefghij", limit=11) == "123456789…"


# --------------------------------------------------------------------------- #
# _is_public_host: the private-address guard used by read_webpage
# --------------------------------------------------------------------------- #
def _addrinfo(*ips):
    """Build a fake socket.getaddrinfo result for the given IP strings."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips]


@pytest.mark.parametrize("hostname", [None, ""])
def test_is_public_host_rejects_missing_hostname(hostname):
    assert backend._is_public_host(hostname) is False


def test_is_public_host_accepts_public_address(monkeypatch):
    monkeypatch.setattr(backend.socket, "getaddrinfo", lambda host, port: _addrinfo("93.184.216.34"))
    assert backend._is_public_host("example.com") is True


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",        # loopback
        "10.0.0.5",         # private
        "172.16.0.1",       # private
        "192.168.1.10",     # private
        "169.254.169.254",  # link-local (cloud metadata endpoint)
        "224.0.0.1",        # multicast
        "::1",              # IPv6 loopback
        "fe80::1%12",       # IPv6 link-local with a scope id
        "fd00::1",          # IPv6 unique-local (private)
    ],
)
def test_is_public_host_rejects_non_public_addresses(monkeypatch, ip):
    monkeypatch.setattr(backend.socket, "getaddrinfo", lambda host, port: _addrinfo(ip))
    assert backend._is_public_host("internal.example") is False


def test_is_public_host_rejects_if_any_resolved_address_is_private(monkeypatch):
    monkeypatch.setattr(
        backend.socket, "getaddrinfo", lambda host, port: _addrinfo("93.184.216.34", "10.0.0.5")
    )
    assert backend._is_public_host("mixed.example") is False


def test_is_public_host_rejects_unresolvable_host(monkeypatch):
    def fail(host, port):
        raise socket.gaierror("name not known")

    monkeypatch.setattr(backend.socket, "getaddrinfo", fail)
    assert backend._is_public_host("no-such-host.invalid") is False


# --------------------------------------------------------------------------- #
# read_webpage (network calls mocked)
# --------------------------------------------------------------------------- #
def test_read_webpage_refuses_private_url_without_fetching(monkeypatch):
    monkeypatch.setattr(backend.socket, "getaddrinfo", lambda host, port: _addrinfo("127.0.0.1"))
    fake_get = MagicMock()
    monkeypatch.setattr(backend.requests, "get", fake_get)

    result = backend.read_webpage.func("http://localhost:8501/admin")

    assert result.startswith("Error: only public")
    fake_get.assert_not_called()


def test_read_webpage_adds_https_and_strips_page_chrome(monkeypatch):
    monkeypatch.setattr(backend.socket, "getaddrinfo", lambda host, port: _addrinfo("93.184.216.34"))
    html = (
        "<html><head><script>var x = 1;</script><style>p{}</style></head>"
        "<body><nav>Menu</nav><p>Hello   world</p><footer>Footer</footer></body></html>"
    )
    fake_get = MagicMock(return_value=MagicMock(text=html))
    monkeypatch.setattr(backend.requests, "get", fake_get)

    result = backend.read_webpage.func("example.com/article")

    assert fake_get.call_args.args[0] == "https://example.com/article"
    assert result == "Hello world"


def test_read_webpage_truncates_long_pages(monkeypatch):
    monkeypatch.setattr(backend.socket, "getaddrinfo", lambda host, port: _addrinfo("93.184.216.34"))
    html = "<p>" + "word " * 5000 + "</p>"
    monkeypatch.setattr(backend.requests, "get", MagicMock(return_value=MagicMock(text=html)))

    assert len(backend.read_webpage.func("https://example.com")) == 6000


# --------------------------------------------------------------------------- #
# get_stock_price (network call mocked)
# --------------------------------------------------------------------------- #
def test_get_stock_price_formats_quote(monkeypatch):
    payload = {"Global Quote": {"01. symbol": "AAPL", "05. price": "190.12", "10. change percent": "1.2%"}}
    fake_get = MagicMock(return_value=MagicMock(json=MagicMock(return_value=payload)))
    monkeypatch.setattr(backend.requests, "get", fake_get)

    result = backend.get_stock_price.func(" aapl ")

    assert fake_get.call_args.kwargs["params"]["symbol"] == "AAPL"
    assert result.splitlines() == ["symbol: AAPL", "price: 190.12", "change_percent: 1.2%"]


def test_get_stock_price_passes_on_service_message(monkeypatch):
    payload = {"Note": "API call frequency exceeded"}
    monkeypatch.setattr(
        backend.requests, "get", MagicMock(return_value=MagicMock(json=MagicMock(return_value=payload)))
    )
    result = backend.get_stock_price.func("AAPL")
    assert result == "Error: no quote found for 'AAPL'. Service said: API call frequency exceeded"


def test_get_stock_price_handles_network_error(monkeypatch):
    monkeypatch.setattr(backend.requests, "get", MagicMock(side_effect=ConnectionError("offline")))
    assert backend.get_stock_price.func("AAPL").startswith("Error: could not reach")


# --------------------------------------------------------------------------- #
# rag_tool output formatting (retriever replaced by a fake)
# --------------------------------------------------------------------------- #
def _config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def test_rag_tool_without_document_asks_for_upload():
    result = backend.rag_tool.func("anything", config=_config(f"no-pdf-{uuid.uuid4()}"))
    assert result.startswith("Error: No document is uploaded")


def test_rag_tool_labels_passages_with_one_based_page_numbers(monkeypatch):
    thread_id = f"t-{uuid.uuid4()}"
    retriever = MagicMock()
    retriever.invoke.return_value = [
        Document(page_content=" First passage. ", metadata={"page": 0}),
        Document(page_content="Second passage.", metadata={}),
    ]
    monkeypatch.setitem(backend._THREAD_RETRIEVERS, thread_id, retriever)

    result = backend.rag_tool.func("question", config=_config(thread_id))

    assert result == "[Page 1]\nFirst passage.\n\n---\n\n[Passage]\nSecond passage."


# --------------------------------------------------------------------------- #
# Message-history trimming in chat_node
# --------------------------------------------------------------------------- #
@pytest.fixture
def captured_prompt(monkeypatch):
    """Replace the LLM with a fake that records the messages it was sent."""
    sent = {}

    def fake_invoke(messages, config=None):
        sent["messages"] = messages
        return AIMessage(content="ok")

    monkeypatch.setattr(backend, "model_with_tools", MagicMock(invoke=fake_invoke))
    return sent


def _turn(i):
    """One question that used a tool: human, AI tool call, tool result, AI answer."""
    return [
        HumanMessage(content=f"q{i}"),
        AIMessage(content="", tool_calls=[{"name": "rag_tool", "args": {"query": f"q{i}"}, "id": f"c{i}"}]),
        ToolMessage(content=f"passages {i}", tool_call_id=f"c{i}"),
        AIMessage(content=f"a{i}"),
    ]


def test_chat_node_sends_short_history_unchanged(captured_prompt):
    history = _turn(0) + _turn(1)
    result = backend.chat_node({"messages": history}, config={})

    sent = captured_prompt["messages"]
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == backend.SYSTEM_PROMPT
    assert sent[1:] == history
    assert result["messages"][0].content == "ok"


def test_chat_node_trims_long_history_to_whole_turns(captured_prompt):
    history = [m for i in range(30) for m in _turn(i)] + [HumanMessage(content="latest")]  # 121 messages
    backend.chat_node({"messages": history}, config={})

    window = captured_prompt["messages"][1:]
    assert len(window) <= backend.MAX_HISTORY_MESSAGES
    assert isinstance(window[0], HumanMessage)      # never starts mid-turn on a tool result
    assert window[-1].content == "latest"           # the newest message is always kept
    assert window == history[-len(window):]         # a contiguous, most-recent slice


# --------------------------------------------------------------------------- #
# Thread metadata (titles) in SQLite
# --------------------------------------------------------------------------- #
def test_touch_thread_sets_title_from_first_message_only():
    thread_id = f"t-{uuid.uuid4()}"
    backend.touch_thread(thread_id, first_message="What   is hybrid retrieval?")
    backend.touch_thread(thread_id, first_message="A later question")

    assert backend._meta_get(thread_id)["title"] == "What is hybrid retrieval?"


def test_thread_document_reports_uploaded_pdf():
    thread_id = f"t-{uuid.uuid4()}"
    assert backend.thread_document(thread_id) is None

    backend._meta_upsert(thread_id, pdf_name="notes.pdf", pdf_pages=3, pdf_chunks=7)
    assert backend.thread_document(thread_id) == {"filename": "notes.pdf", "pages": 3, "chunks": 7}
