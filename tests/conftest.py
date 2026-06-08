"""
tests/conftest.py — Shared fixtures and mocks for all tests.

We mock out Qdrant and Gemini entirely so tests:
- Run instantly with no network calls
- Don't consume API quota
- Don't need real credentials in CI
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Mock environment — must be set before app is imported
# ---------------------------------------------------------------------------
MOCK_ENV = {
    "GOOGLE_API_KEY": "fake-google-key",
    "GEMINI_CHAT_MODEL": "gemini-2.5-flash",
    "GEMINI_EMBEDDING_MODEL": "gemini-embedding-2",
    "QDRANT_URL": "https://fake.qdrant.io",
    "QDRANT_API_KEY": "fake-qdrant-key",
    "QDRANT_COLLECTION_NAME": "rag_documents",
    "LOG_LEVEL": "INFO",
    "API_KEY": "test-api-key-123",
    "LANGCHAIN_TRACING_V2": "false",
    "LANGCHAIN_API_KEY": "fake-langsmith-key",
    "LANGCHAIN_PROJECT": "rag-app-test",
}


@pytest.fixture(scope="session")
def mock_rag_chain():
    """A mock RAG chain that returns a fake answer instantly."""
    chain = MagicMock()
    chain.invoke.return_value = {"result": "Jane Smith and John Doe founded Acme in 1995."}
    return chain


@pytest.fixture(scope="session")
def mock_conversational_chain():
    """A mock conversational chain that returns a fake answer instantly."""
    chain = MagicMock()
    chain.invoke.return_value = {"answer": "Jane Smith and John Doe founded Acme in 1995."}
    return chain


@pytest.fixture(scope="session")
def client(mock_rag_chain, mock_conversational_chain):
    """
    Returns a FastAPI TestClient with all external services mocked out.
    The session scope means the app starts up once for all tests.
    """
    with patch.dict("os.environ", MOCK_ENV):
        with patch("app.rag.build_rag_chain", return_value=mock_rag_chain):
            with patch("app.rag.build_conversational_chain", return_value=mock_conversational_chain):
                with patch("app.rag.QdrantVectorStore"):
                    with patch("app.rag.GoogleGenerativeAIEmbeddings"):
                        with patch("app.rag.ChatGoogleGenerativeAI"):
                            from app.main import app
                            with TestClient(app) as c:
                                yield c


@pytest.fixture
def auth_headers():
    """Valid auth headers for protected endpoints."""
    return {"Authorization": "Bearer test-api-key-123"}


@pytest.fixture
def wrong_auth_headers():
    """Invalid auth headers."""
    return {"Authorization": "Bearer wrong-key"}