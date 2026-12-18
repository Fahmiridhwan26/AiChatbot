import logging
import sqlite3

import pytest
from fastapi.testclient import TestClient

import api
import db

SOURCE = {"source": "p.pdf", "heading": "Dental", "page": 3.0, "text": "RM300 per year.", "score": 0.61}


@pytest.fixture
def client(monkeypatch, user_headers):
    monkeypatch.setattr(api, "answer_question", lambda q, index: ("RM300 per year.", [SOURCE]))
    api.app.dependency_overrides[api.index_dependency] = lambda: object()
    yield TestClient(api.app, headers=user_headers)
    api.app.dependency_overrides.clear()


def ask(client, question="What is the dental limit?"):
    return client.post("/ask", json={"question": question}).json()


def test_ask_returns_a_request_id_and_saves_the_question(client):
    body = ask(client)
    assert len(body["request_id"]) == 12
    saved = db.get_query(body["request_id"])
    assert saved["question"] == "What is the dental limit?"
    assert saved["answer"] == "RM300 per year."
    assert saved["sources"][0]["heading"] == "Dental"


def test_the_request_id_matches_the_response_header(client):
    response = client.post("/ask", json={"question": "dental limit?"})
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_thumbs_up_is_saved(client):
    request_id = ask(client)["request_id"]
    response = client.post("/feedback", json={"request_id": request_id, "rating": "up"})
    assert response.status_code == 200
    assert db.get_query(request_id)["rating"] == 1


def test_thumbs_down_with_a_comment_is_saved(client):
    request_id = ask(client)["request_id"]
    client.post("/feedback", json={"request_id": request_id, "rating": "down", "comment": "too vague"})
    saved = db.get_query(request_id)
    assert saved["rating"] == -1
    assert saved["comment"] == "too vague"


def test_changing_your_mind_updates_the_rating(client):
    request_id = ask(client)["request_id"]
    client.post("/feedback", json={"request_id": request_id, "rating": "up"})
    client.post("/feedback", json={"request_id": request_id, "rating": "down"})
    assert db.get_query(request_id)["rating"] == -1


def test_feedback_for_an_unknown_request_gives_404(client):
    response = client.post("/feedback", json={"request_id": "0123456789ab", "rating": "up"})
    assert response.status_code == 404


@pytest.mark.parametrize("payload", [
    {"request_id": "0123456789ab", "rating": "maybe"},          # not up or down
    {"request_id": "0123456789ab", "rating": 5},                # wrong type
    {"request_id": "not-an-id", "rating": "up"},                # wrong id shape
    {"request_id": "0123456789ab", "rating": "up", "comment": "x" * 501},   # too long
    {"rating": "up"},                                           # id missing
])
def test_invalid_feedback_is_rejected_with_422(client, payload):
    assert client.post("/feedback", json=payload).status_code == 422


def test_a_database_failure_does_not_stop_the_answer(client, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")
    monkeypatch.setattr(db, "save_query", broken)
    caplog.set_level(logging.ERROR)
    response = client.post("/ask", json={"question": "dental limit?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "RM300 per year."
    assert any(r.getMessage() == "db_write_failed" for r in caplog.records)


def test_a_database_failure_on_feedback_gives_503_without_details(client, monkeypatch):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")
    monkeypatch.setattr(db, "save_feedback", broken)
    response = client.post("/feedback", json={"request_id": "0123456789ab", "rating": "up"})
    assert response.status_code == 503
    assert "disk full" not in response.text