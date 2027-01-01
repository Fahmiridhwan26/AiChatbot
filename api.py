import logging
import os
import sqlite3
import time
import uuid
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pinecone.exceptions import PineconeException
from pydantic import BaseModel, Field, field_validator

import db
from auth import Client, rate_limited, require_admin
from llm import ChatbotError, answer_question
from logging_setup import request_id_var, setup_logging
from store import get_index

# In a container, logs go to the terminal only (LOG_FILE is set to empty there)
setup_logging(level=os.getenv("LOG_LEVEL", "INFO"), log_file=os.getenv("LOG_FILE", "logs/app.log") or None)
logger = logging.getLogger("policy-api")

app = FastAPI(title="Policy Chatbot API", version="1.3.0")


# ---------- Logging: one id per request, one summary line per request ----------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = uuid.uuid4().hex[:12]
    token = request_id_var.set(request_id)       # every log line from now on carries this id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_crashed", extra={"method": request.method, "path": request.url.path})
        raise
    else:
        response.headers["X-Request-ID"] = request_id
        logger.info("request_finished", extra={
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": round((time.perf_counter() - started) * 1000),
        })
        return response
    finally:
        request_id_var.reset(token)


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
    request_id: str          # the client sends this back with its feedback
    answer: str
    sources: list[Source]
    latency_ms: int


class FeedbackRequest(BaseModel):
    request_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)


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
        logger.error("index_unavailable", extra={"reason": str(e)})
        raise HTTPException(status_code=503, detail="The policy search is unavailable. Try again later.")


# ---------- Endpoints ----------

@app.get("/health")
def health():
    """Is the server running? Used by Docker and hosting platforms later."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, client: Client = Depends(rate_limited), index=Depends(index_dependency)):
    """Answer one question from the policy documents."""
    started = time.perf_counter()
    try:
        answer, sources = answer_question(request.question, index)
    except ChatbotError as e:
        logger.error("upstream_failure", extra={"reason": str(e)})   # details stay in our logs
        raise HTTPException(status_code=503, detail="The answer service is unavailable. Try again later.")

    latency_ms = round((time.perf_counter() - started) * 1000)
    logger.info("answered", extra={
        "client": client.name, "sources": len(sources), "refused": not sources, "latency_ms": latency_ms,
    })

    request_id = request_id_var.get()
    try:
        db.save_query(request_id, request.question, answer, sources, latency_ms, client=client.name)
    except sqlite3.Error as e:
        # Fallback: the user still gets their answer even if we cannot record it
        logger.error("db_write_failed", extra={"reason": str(e)})

    return AskResponse(request_id=request_id, answer=answer, sources=sources, latency_ms=latency_ms)


@app.post("/feedback")
def feedback(body: FeedbackRequest, client: Client = Depends(rate_limited)):
    """Record a thumbs up or down for an earlier answer."""
    try:
        found = db.save_feedback(body.request_id, 1 if body.rating == "up" else -1, body.comment, client=client.name)
    except sqlite3.Error as e:
        logger.error("db_write_failed", extra={"reason": str(e)})
        raise HTTPException(status_code=503, detail="Feedback could not be saved. Try again later.")
    if not found:
        raise HTTPException(status_code=404, detail="Unknown request_id.")
    logger.info("feedback_saved", extra={"client": client.name, "rating": body.rating})
    return {"status": "saved"}


# ---------- Admin endpoints (admin role only) ----------

@app.get("/admin/stats")
def admin_stats(admin: Client = Depends(require_admin)):
    """Totals only: no question text."""
    try:
        return db.get_stats()
    except sqlite3.Error as e:
        logger.error("db_read_failed", extra={"reason": str(e)})
        raise HTTPException(status_code=503, detail="Statistics are unavailable. Try again later.")


@app.get("/admin/downvotes")
def admin_downvotes(limit: int = Query(10, ge=1, le=100), admin: Client = Depends(require_admin)):
    """Answers people marked as bad, with the question text. That is why it is admin only."""
    try:
        return db.recent_downvotes(limit)
    except sqlite3.Error as e:
        logger.error("db_read_failed", extra={"reason": str(e)})
        raise HTTPException(status_code=503, detail="Feedback list is unavailable. Try again later.")
