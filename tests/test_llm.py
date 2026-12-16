import pytest
from openai import OpenAIError
from pinecone.exceptions import PineconeException

import llm

GOOD = {"source": "p.pdf", "heading": "Dental", "page": 3, "text": "RM300 per year.", "score": 0.6}
WEAK = {**GOOD, "score": 0.05}


class FakeOpenAI:
    """Pretends to be the OpenAI client and records whether it was used."""
    calls = 0

    def __init__(self, reply="RM300 per year.", error=None):
        self.reply, self.error = reply, error
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        FakeOpenAI.calls += 1
        if self.error:
            raise self.error
        message = type("M", (), {"content": f"  {self.reply}  "})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    FakeOpenAI.calls = 0
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def test_weak_match_is_refused_without_calling_the_llm(monkeypatch):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [WEAK])
    monkeypatch.setattr(llm, "OpenAI", lambda: FakeOpenAI())
    answer, sources = llm.answer_question("capital of France?", index=None)
    assert answer == "I don't know."
    assert sources == []
    assert FakeOpenAI.calls == 0          # the cutoff saved us an API call (and its cost)


def test_good_match_returns_the_llm_answer_and_sources(monkeypatch):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD, WEAK])
    monkeypatch.setattr(llm, "OpenAI", lambda: FakeOpenAI())
    answer, sources = llm.answer_question("dental limit?", index=None)
    assert answer == "RM300 per year."    # whitespace stripped
    assert sources == [GOOD]              # the weak result is not shown as a source


def test_pinecone_failure_becomes_chatbot_error(monkeypatch):
    def boom(q, index, top_k):
        raise PineconeException("service down")
    monkeypatch.setattr(llm, "retrieve", boom)
    with pytest.raises(llm.ChatbotError):
        llm.answer_question("anything", index=None)


def test_missing_api_key_becomes_chatbot_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD])
    with pytest.raises(llm.ChatbotError, match="OPENAI_API_KEY"):
        llm.answer_question("dental limit?", index=None)


def test_openai_failure_becomes_chatbot_error(monkeypatch):
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: [GOOD])
    monkeypatch.setattr(llm, "OpenAI", lambda: FakeOpenAI(error=OpenAIError("rate limited")))
    with pytest.raises(llm.ChatbotError):
        llm.answer_question("dental limit?", index=None)


def test_prompt_contains_heading_and_question():
    prompt = llm.build_prompt("dental limit?", [GOOD])
    assert "[Excerpt 1: Dental]" in prompt
    assert "Question: dental limit?" in prompt