import logging
import os
import time
from dataclasses import dataclass

import hybrid
from embedder import embed_texts
from store import NAMESPACE

logger = logging.getLogger("policy-retriever")

MODES = ("dense", "bm25", "hybrid")


def _text(name, default):
    return os.getenv(name, default).strip() or default


def _number(name, default, cast):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


@dataclass(frozen=True)
class RetrievalConfig:
    """Every retrieval setting in one place. The defaults reproduce the original pipeline
    exactly (dense vector search, no reranking), so nothing changes until you opt in."""
    mode: str = "dense"                    # dense | bm25 | hybrid (hybrid = dense + BM25 fused with RRF)
    dense_candidates: int = 10             # how many chunks Pinecone returns when fusing or reranking
    bm25_candidates: int = 10              # how many chunks BM25 returns when fusing
    rrf_k: int = 60                        # RRF constant; bigger = ranks matter less
    rerank: bool = False                   # run the cross-encoder on the candidates
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 8             # how many fused candidates the cross-encoder scores
    rerank_min_score: float | None = None  # drop chunks the cross-encoder scores below this (None = off)
    corpus_ttl: float = 600.0              # seconds before the BM25 corpus is re-read from Pinecone

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"RETRIEVAL_MODE must be one of {MODES}, got {self.mode!r}")
        for name in ("dense_candidates", "bm25_candidates", "rrf_k", "rerank_candidates"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")

    @classmethod
    def from_env(cls):
        return cls(
            mode=_text("RETRIEVAL_MODE", "dense").lower(),
            dense_candidates=_number("DENSE_CANDIDATES", 10, int),
            bm25_candidates=_number("BM25_CANDIDATES", 10, int),
            rrf_k=_number("RRF_K", 60, int),
            rerank=_text("RERANK", "false").lower() in ("1", "true", "yes", "on"),
            rerank_model=_text("RERANK_MODEL", cls.rerank_model),
            rerank_candidates=_number("RERANK_CANDIDATES", 8, int),
            rerank_min_score=_number("RERANK_MIN_SCORE", None, float),
            corpus_ttl=_number("CORPUS_TTL_SECONDS", 600.0, float),
        )


# Read once at start-up: a typo in .env stops the server with a clear message
# instead of failing on every request.
DEFAULT_CONFIG = RetrievalConfig.from_env()


def matches_to_results(response):
    results = []
    for match in response.matches:
        meta = match.metadata or {}
        results.append({
            "id": getattr(match, "id", None),
            "source": meta.get("source", "unknown"), "heading": meta.get("heading"),
            "page": meta.get("page"), "text": meta.get("text", ""), "score": match.score,
        })
    return results


def dense_search(query_vector, index, n):
    """The original search: Pinecone cosine similarity. `score` is the cosine score."""
    response = index.query(vector=query_vector, top_k=n, namespace=NAMESPACE, include_metadata=True)
    results = matches_to_results(response)
    for rank, r in enumerate(results, start=1):
        r["dense_score"], r["dense_rank"] = r["score"], rank
    return results


def retrieve_with_trace(question, index, top_k=2, config=None):
    """Return (results, trace). `trace` says what actually ran (including any fallback) and
    how long each step took, so the benchmark can check it measured what it meant to.

    Every result keeps the keys the app already uses (source, heading, page, text, score).
    `score` is always the cosine similarity, because the refusal cutoff in llm.py was tuned
    on that scale. The other scores are kept for debugging: dense_score, bm25_score,
    rrf_score, rerank_score (and the matching *_rank fields).
    Errors from the vector search itself are raised, as before. Errors in the optional
    parts (BM25 corpus, reranker) are logged and the pipeline falls back.
    """
    config = config or DEFAULT_CONFIG
    clock = time.perf_counter
    started = clock()
    trace = {"mode_requested": config.mode, "mode_used": config.mode, "rerank_used": False, "fallbacks": []}
    pool = max(top_k, config.dense_candidates if config.mode == "hybrid" or config.rerank else top_k)

    # --- keyword search (in memory, so it runs first and can fall back before the network call)
    corpus, sparse, mode = None, [], config.mode
    if mode in ("bm25", "hybrid"):
        t = clock()
        try:
            corpus = hybrid.get_corpus(index, NAMESPACE, config.corpus_ttl)
            sparse = corpus.search(question, max(top_k, config.bm25_candidates if mode == "hybrid" or config.rerank else top_k))
        except Exception as error:      # optional feature: never let it stop the chatbot answering
            logger.warning("bm25_unavailable", extra={"error": f"{type(error).__name__}: {error}"})
            trace["fallbacks"].append("bm25_unavailable")
            mode = trace["mode_used"] = "dense"
        trace["bm25_ms"] = round((clock() - t) * 1000, 1)

    # --- vector search (errors here are real failures and are raised)
    dense, query_vector = [], None
    if mode in ("dense", "hybrid"):
        t = clock()
        query_vector = embed_texts([question])[0].tolist()
        trace["embed_ms"] = round((clock() - t) * 1000, 1)
        t = clock()
        dense = dense_search(query_vector, index, pool)
        trace["dense_ms"] = round((clock() - t) * 1000, 1)

    # --- combine
    if mode == "dense":
        candidates = dense
    elif mode == "bm25":
        candidates = [{**r, "score": r["bm25_score"]} for r in sparse]   # not on the cosine scale
    else:
        t = clock()
        candidates = hybrid.rrf_fuse(dense, sparse, k=config.rrf_k)
        for r in candidates:
            if r.get("dense_score") is None:        # found by BM25 only: work out its cosine ourselves
                vector = corpus.vectors.get(r["id"]) if corpus else None
                r["dense_score"] = hybrid.cosine(query_vector, vector) if vector else None
            r["score"] = r["dense_score"] if r["dense_score"] is not None else 0.0
        trace["fuse_ms"] = round((clock() - t) * 1000, 1)
    candidates = hybrid.dedupe(candidates)

    # --- rerank (optional)
    if config.rerank and candidates:
        t = clock()
        try:
            candidates = hybrid.rerank(question, candidates[:max(top_k, config.rerank_candidates)], config.rerank_model)
            trace["rerank_used"] = True
            if config.rerank_min_score is not None:
                candidates = [r for r in candidates if r["rerank_score"] >= config.rerank_min_score]
        except Exception as error:
            logger.warning("rerank_failed", extra={"error": f"{type(error).__name__}: {error}"})
            trace["fallbacks"].append("rerank_failed")
        trace["rerank_ms"] = round((clock() - t) * 1000, 1)

    results = candidates[:top_k]
    trace["total_ms"] = round((clock() - started) * 1000, 1)
    if trace["fallbacks"] or config.mode != "dense" or config.rerank:
        logger.info("retrieval_pipeline", extra={k: v for k, v in trace.items() if k != "fallbacks"} | {"fallbacks": ",".join(trace["fallbacks"])})
    return results, trace


def retrieve(question, index, top_k=2, config=None):
    """Same signature as before. Returns the top_k chunks, best first."""
    return retrieve_with_trace(question, index, top_k, config)[0]