"""Make `langgraph_rag_backend` importable without API keys, network or heavy ML packages.

The backend builds its model, tools and graph at import time. For unit tests of the
pure helpers we replace the heavy / networked libraries (Groq, Chroma, HuggingFace,
LangGraph, ...) with MagicMock stand-ins. `langchain_core` stays real, so the
`@tool` functions and `trim_messages` behave exactly as in the app.
"""

import os
import sys
import tempfile
from unittest.mock import MagicMock

STUBBED_MODULES = [
    "dotenv",  # so a developer's local .env can't change the test setup
    "langchain",
    "langchain.retrievers",
    "langchain.retrievers.document_compressors",
    "langchain_community",
    "langchain_community.cross_encoders",
    "langchain_community.document_loaders",
    "langchain_community.retrievers",
    "langchain_community.tools",
    "langchain_community.tools.tavily_search",
    "langchain_community.utilities",
    "langchain_community.vectorstores",
    "langchain_groq",
    "langchain_huggingface",
    # langchain_text_splitters is NOT stubbed: langchain_core's trim_messages checks against it.
    "langgraph",
    "langgraph.checkpoint",
    "langgraph.checkpoint.sqlite",
    "langgraph.graph",
    "langgraph.graph.message",
    "langgraph.prebuilt",
]

for name in STUBBED_MODULES:
    sys.modules[name] = MagicMock(name=name)

# The backend refuses to start without a Groq key; any placeholder will do because ChatGroq is stubbed.
os.environ["GROQ_API_KEY"] = "test-placeholder"
os.environ.pop("TAVILY_API_KEY", None)
os.environ.pop("ALPHA_VANTAGE_API_KEY", None)
# Keep the test database out of the project folder.
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="rag_tests_")
