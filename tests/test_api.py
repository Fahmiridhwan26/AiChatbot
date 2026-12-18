import pytest
from fastapi.testclient import TestClient

import api
from llm import ChatbotError

SOURCE = {"source": "p.pdf", "heading": "Dental", "page": 3.0, "text": "RM300 per year.", "score": 0.61}


@pytest.fixture
def client(user_headers):
    api.app.dependency_overrides[api.index_dependency] = lambda: object()   # no real Pinecone
    yield TestClient(api.app, headers=user_headers)
    api.app.dependency_overrides.clear()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_answer_sources_and_latency(client, monkeypatch):
    monkeypatch.setattr(api, "answer_question", lambda q, index: ("RM300 per year.", [SOURCE]))
    response = client.post("/ask", json={"question": "What is the dental limit?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "RM300 per year."
    assert body["sources"][0]["heading"] == "Dental"
    assert body["sources"][0]["page"] == 3            # Pinecone's 3.0 became the whole number 3
    assert isinstance(body["latency_ms"], int)


def test_the_question_is_cleaned_before_use(client, monkeypatch):
    seen = {}

    def fake(question, index):
        seen["question"] = question
        return "ok", []

    monkeypatch.setattr(api, "answer_question", fake)
    client.post("/ask", json={"question": "   dental limit?   "})
    assert seen["question"] == "dental limit?"


def test_refusal_is_a_normal_200(client, monkeypatch):
    monkeypatch.setattr(api, "answer_question", lambda q, index: ("I don't know.", []))
    response = client.post("/ask", json={"question": "capital of France?"})
    assert response.status_code == 200
    assert response.json()["sources"] == []


@pytest.mark.parametrize("payload", [
    {},                                  # field missing
    {"question": ""},                    # empty
    {"question": "  a "},                # only one visible character
    {"question": "x" * 501},             # too long
    {"question": 123},                   # wrong type
])
def test_bad_input_is_rejected_with_422(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_upstream_failure_gives_503_without_leaking_details(client, monkeypatch):
    def fail(q, index):
        raise ChatbotError("OpenAI key sk-secret rejected")
    monkeypatch.setattr(api, "answer_question", fail)
    response = client.post("/ask", json={"question": "dental limit?"})
    assert response.status_code == 503
    assert "sk-secret" not in response.text


def test_unreachable_index_gives_503(monkeypatch, user_headers):
    def no_index():
        raise RuntimeError("Index does not exist yet")
    monkeypatch.setattr(api, "_connect", no_index)
    response = TestClient(api.app, headers=user_headers).post("/ask", json={"question": "dental limit?"})
    assert response.status_code == 503