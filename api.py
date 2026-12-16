import logging
import time
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pinecone.exceptions import PineconeException
from pydantic import BaseModel, Field, field_validator

from llm import ChatbotError, answer_question
from store import get_index

logger = logging.getLogger("policy-api")

app = FastAPI(title="Policy Chatbot API", version="1.0.0")


# ---------- Data shapes (the API "contract") ----------

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question must contain at least 3 visible characters")
        return value


class Source(BaseModel):
    source: str
    heading: str | None = None
    page: int | None = None
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int


# ---------- Dependency: the Pinecone connection ----------

@lru_cache
def _connect():
    """Connect once and reuse. lru_cache does NOT remember failures, so if Pinecone
    was down on one request, the next request tries again."""
    return get_index()


def index_dependency():
    try:
        return _connect()
    except (RuntimeError, PineconeException) as e:
        logger.error("Cannot reach the vector index: %s", e)
        raise HTTPException(status_code=503, detail="The policy search is unavailable. Try again later.")


# ---------- Endpoints ----------

@app.get("/health")
def health():
    """Is the server running? Used by Docker and hosting platforms later."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, index=Depends(index_dependency)):
    """Answer one question from the policy documents."""
    started = time.perf_counter()
    try:
        answer, sources = answer_question(request.question, index)
    except ChatbotError as e:
        logger.error("Upstream failure: %s", e)      # details stay in our logs
        raise HTTPException(status_code=503, detail="The answer service is unavailable. Try again later.")

    return AskResponse(
        answer=answer,
        sources=sources,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )