"""
tests/test_api.py — API endpoint tests.
All external services (Gemini, Qdrant) are mocked via conftest.py.
"""

import pytest


# ---------------------------------------------------------------------------
# Public endpoints
# ---------------------------------------------------------------------------
class TestRoot:
    def test_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_returns_correct_fields(self, client):
        data = response = client.get("/").json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data

    def test_name_is_correct(self, client):
        data = client.get("/").json()
        assert data["name"] == "Production RAG API"


class TestHealth:
    def test_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_status_is_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_returns_correct_fields(self, client):
        data = client.get("/health").json()
        assert "chat_model" in data
        assert "embedding_model" in data
        assert "vector_store" in data
        assert "qdrant_url" in data
        assert "langsmith_project" in data

    def test_correct_model_names(self, client):
        data = client.get("/health").json()
        assert data["chat_model"] == "gemini-2.5-flash"
        assert data["embedding_model"] == "gemini-embedding-2"


# ---------------------------------------------------------------------------
# /ask endpoint
# ---------------------------------------------------------------------------
class TestAsk:
    def test_no_auth_returns_401(self, client):
        response = client.post("/ask", json={"question": "Who founded Acme?"})
        assert response.status_code == 401

    def test_wrong_key_returns_401(self, client, wrong_auth_headers):
        response = client.post(
            "/ask",
            json={"question": "Who founded Acme?"},
            headers=wrong_auth_headers,
        )
        assert response.status_code == 401

    def test_valid_question_returns_200(self, client, auth_headers):
        response = client.post(
            "/ask",
            json={"question": "Who founded Acme?"},
            headers=auth_headers,
        )
        assert response.status_code == 200

    def test_response_has_correct_fields(self, client, auth_headers):
        response = client.post(
            "/ask",
            json={"question": "Who founded Acme?"},
            headers=auth_headers,
        )
        data = response.json()
        assert "question" in data
        assert "answer" in data

    def test_response_echoes_question(self, client, auth_headers):
        response = client.post(
            "/ask",
            json={"question": "Who founded Acme?"},
            headers=auth_headers,
        )
        data = response.json()
        assert data["question"] == "Who founded Acme?"

    def test_empty_question_returns_422(self, client, auth_headers):
        response = client.post(
            "/ask",
            json={"question": ""},
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_whitespace_question_returns_422(self, client, auth_headers):
        response = client.post(
            "/ask",
            json={"question": "   "},
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_missing_question_field_returns_422(self, client, auth_headers):
        response = client.post(
            "/ask",
            json={},
            headers=auth_headers,
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# /ask/stream endpoint
# ---------------------------------------------------------------------------
class TestAskStream:
    def test_no_auth_returns_401(self, client):
        response = client.post("/ask/stream", json={"question": "Who founded Acme?"})
        assert response.status_code == 401

    def test_wrong_key_returns_401(self, client, wrong_auth_headers):
        response = client.post(
            "/ask/stream",
            json={"question": "Who founded Acme?"},
            headers=wrong_auth_headers,
        )
        assert response.status_code == 401

    def test_empty_question_returns_422(self, client, auth_headers):
        response = client.post(
            "/ask/stream",
            json={"question": ""},
            headers=auth_headers,
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# /ask/chat endpoint
# ---------------------------------------------------------------------------
class TestAskChat:
    def test_no_auth_returns_401(self, client):
        response = client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?", "session_id": "test-session"},
        )
        assert response.status_code == 401

    def test_wrong_key_returns_401(self, client, wrong_auth_headers):
        response = client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?", "session_id": "test-session"},
            headers=wrong_auth_headers,
        )
        assert response.status_code == 401

    def test_valid_request_returns_200(self, client, auth_headers):
        response = client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?", "session_id": "test-session"},
            headers=auth_headers,
        )
        assert response.status_code == 200

    def test_response_has_correct_fields(self, client, auth_headers):
        response = client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?", "session_id": "test-session"},
            headers=auth_headers,
        )
        data = response.json()
        assert "question" in data
        assert "answer" in data
        assert "session_id" in data

    def test_response_echoes_session_id(self, client, auth_headers):
        response = client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?", "session_id": "my-session-abc"},
            headers=auth_headers,
        )
        data = response.json()
        assert data["session_id"] == "my-session-abc"

    def test_empty_question_returns_422(self, client, auth_headers):
        response = client.post(
            "/ask/chat",
            json={"question": "", "session_id": "test-session"},
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_empty_session_id_returns_422(self, client, auth_headers):
        response = client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?", "session_id": ""},
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_missing_session_id_returns_422(self, client, auth_headers):
        response = client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?"},
            headers=auth_headers,
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# DELETE /ask/chat/{session_id}
# ---------------------------------------------------------------------------
class TestClearSession:
    def test_no_auth_returns_401(self, client):
        response = client.delete("/ask/chat/test-session")
        assert response.status_code == 401

    def test_clear_nonexistent_session(self, client, auth_headers):
        response = client.delete(
            "/ask/chat/nonexistent-session-xyz",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["cleared"] is False

    def test_clear_existing_session(self, client, auth_headers):
        # First create a session by asking a question
        client.post(
            "/ask/chat",
            json={"question": "Who founded Acme?", "session_id": "session-to-clear"},
            headers=auth_headers,
        )
        # Then clear it
        response = client.delete(
            "/ask/chat/session-to-clear",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["cleared"] is True
        assert data["session_id"] == "session-to-clear"