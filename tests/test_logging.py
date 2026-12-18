import json
import logging

import pytest
from fastapi.testclient import TestClient

import api
import llm
from logging_setup import JsonFormatter

GOOD = {"source": "p.pdf", "heading": "Dental", "page": 3, "text": "RM300 per year.", "score": 0.61}
WEAK = {**GOOD, "score": 0.05}
QUESTION = "What is the secret dental limit?"


class FakeOpenAI:
    """Pretends to be OpenAI, including the token counts it reports."""

    def __init__(self):
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        message = type("M", (), {"content": "RM300 per year."})()
        usage = type("U", (), {"prompt_tokens": 120, "completion_tokens": 15})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()], "usage": usage})()


@pytest.fixture
def client(monkeypatch, caplog, user_headers):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(llm, "OpenAI", lambda: FakeOpenAI())
    api.app.dependency_overrides[api.index_dependency] = lambda: object()
    yield TestClient(api.app, headers=user_headers)
    api.app.dependency_overrides.clear()


def events(caplog):
    return {r.getMessage(): r for r in caplog.records}


def test_every_response_has_a_request_id_and_ids_differ(client, monkeypatch):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD])
    first = client.post("/ask", json={"question": QUESTION})
    second = client.post("/ask", json={"question": QUESTION})
    assert len(first.headers["X-Request-ID"]) == 12
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]


def test_log_lines_from_inside_the_request_share_its_id(client, monkeypatch, caplog):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD])
    response = client.post("/ask", json={"question": QUESTION})
    request_id = response.headers["X-Request-ID"]
    logged = events(caplog)
    for name in ("retrieval", "llm_call", "answered", "request_finished"):
        assert logged[name].request_id == request_id, name


def test_llm_call_logs_token_counts_and_timings(client, monkeypatch, caplog):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD])
    client.post("/ask", json={"question": QUESTION})
    call = events(caplog)["llm_call"]
    assert call.prompt_tokens == 120
    assert call.completion_tokens == 15
    assert call.model == llm.model
    assert isinstance(call.llm_ms, int)
    assert isinstance(events(caplog)["retrieval"].retrieval_ms, int)


def test_cutoff_refusal_is_logged_and_no_llm_call_happens(client, monkeypatch, caplog):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [WEAK])
    client.post("/ask", json={"question": QUESTION})
    logged = events(caplog)
    assert "refused_by_cutoff" in logged
    assert "llm_call" not in logged
    assert logged["answered"].refused is True


def test_request_summary_has_status_and_duration(client, monkeypatch, caplog):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD])
    client.post("/ask", json={"question": QUESTION})
    finished = events(caplog)["request_finished"]
    assert finished.status == 200
    assert finished.path == "/ask"
    assert finished.duration_ms >= 0


def test_the_question_text_is_never_written_to_the_logs(client, monkeypatch, caplog):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD])
    client.post("/ask", json={"question": QUESTION})
    formatter = JsonFormatter()
    everything = "\n".join(formatter.format(r) for r in caplog.records)
    assert "secret dental" not in everything
    assert events(caplog)["retrieval"].question_chars == len(QUESTION)


def test_a_failed_request_is_logged_with_its_id_and_a_503(client, monkeypatch, caplog):
    def boom(q, index, top_k):
        from pinecone.exceptions import PineconeException
        raise PineconeException("down")
    monkeypatch.setattr(llm, "retrieve", boom)
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 503
    failure = events(caplog)["upstream_failure"]
    assert failure.levelname == "ERROR"
    assert failure.request_id == response.headers["X-Request-ID"]


def test_json_formatter_produces_one_valid_json_line_with_extras():
    record = logging.LogRecord("demo", logging.INFO, __file__, 1, "something_happened", (), None)
    record.request_id = "abc123"
    record.duration_ms = 42
    line = JsonFormatter().format(record)
    data = json.loads(line)
    assert "\n" not in line
    assert data["event"] == "something_happened"
    assert data["request_id"] == "abc123"
    assert data["duration_ms"] == 42