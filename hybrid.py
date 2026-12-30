"""Building blocks for hybrid retrieval: BM25 keyword search, Reciprocal Rank Fusion,
duplicate removal and cross-encoder reranking.

Everything here is a plain function or a small class that works on lists of "result"
dicts, the same shape retriever.py already returns:

    {"id", "source", "heading", "page", "text", "score", ...extra debug fields}

Nothing in this file talks to OpenAI, and the only Pinecone calls are in load_chunks().
"""
import logging
import math
import re
import threading
import time
from collections import Counter
from functools import lru_cache

logger = logging.getLogger("policy-retriever")

STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how "
    "i if in into is it its me my of on or our should so than that the their them then "
    "there these they this to was we were what when where which who whom why will with "
    "would you your".split()
)
_PIECES = re.compile(r"[a-z]+|[0-9]+")      # "RM250" -> "rm", "250", so "RM 250" matches too


def tokenize(text):
    """Lower-case words and numbers, without filler words, with a crude plural fix
    ("days" -> "day") so a question and the policy agree on word forms."""
    tokens = []
    for piece in _PIECES.findall((text or "").lower()):
        if piece in STOPWORDS:
            continue
        if len(piece) > 3 and piece.endswith("s") and not piece.endswith("ss") and piece.isalpha():
            piece = piece[:-1]
        tokens.append(piece)
    return tokens


def normalise_text(text):
    return " ".join((text or "").lower().split())


# ---------------------------------------------------------------- BM25

class BM25:
    """Okapi BM25 (the keyword scoring used by search engines), written out in full.

    score(doc) = sum over query words of  idf(word) * f * (k1 + 1) / (f + k1 * (1 - b + b * len/avg_len))
    f is how often the word appears in the document. idf uses the "+1" form, so it is
    never negative, even in a very small collection like ours.
    """

    def __init__(self, documents_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(documents_tokens)
        self.lengths = [len(d) for d in documents_tokens]
        self.avg_length = (sum(self.lengths) / self.n) if self.n else 0.0
        self.term_counts = [Counter(d) for d in documents_tokens]
        document_frequency = Counter()
        for d in documents_tokens:
            document_frequency.update(set(d))
        self.idf = {
            term: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def scores(self, query_tokens):
        result = [0.0] * self.n
        for term in set(query_tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, counts in enumerate(self.term_counts):
                f = counts.get(term, 0)
                if f:
                    norm = 1 - self.b + self.b * self.lengths[i] / self.avg_length
                    result[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        return result


class Corpus:
    """All chunks of the policy, held in memory so BM25 can search them.

    Chunks without any text are skipped (nothing to match on). Vectors are kept apart
    from the chunk dicts so they never leak into results or API responses.
    """

    def __init__(self, chunks):
        self.chunks, self.vectors, self.skipped = [], {}, 0
        for c in chunks:
            if not (c.get("text") or "").strip() or not c.get("id"):
                self.skipped += 1
                continue
            self.chunks.append({k: c.get(k) for k in ("id", "source", "heading", "page", "text")})
            if c.get("vector"):
                self.vectors[c["id"]] = list(c["vector"])
        self.bm25 = BM25([tokenize(c["text"]) for c in self.chunks])

    def search(self, query, n):
        """Top n chunks by BM25. Chunks sharing no word with the query are not returned."""
        scores = self.bm25.scores(tokenize(query))
        order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))[:n]
        return [
            {**self.chunks[i], "bm25_score": scores[i], "bm25_rank": rank}
            for rank, i in enumerate(order, start=1)
        ]


def load_chunks(index, namespace, batch_size=100):
    """Read every chunk back out of Pinecone, so BM25 searches exactly what the vector
    search searches (same ids, same text, no second copy of the documents to keep in sync)."""
    ids = [vector_id for page in index.list(namespace=namespace) for vector_id in page]
    chunks = []
    for start in range(0, len(ids), batch_size):
        response = index.fetch(ids=ids[start:start + batch_size], namespace=namespace)
        for vector_id, vector in response.vectors.items():
            meta = vector.metadata or {}
            chunks.append({
                "id": vector_id, "source": meta.get("source", "unknown"), "heading": meta.get("heading"),
                "page": meta.get("page"), "text": meta.get("text", ""), "vector": vector.values,
            })
    return chunks


_cache = {}
_cache_lock = threading.Lock()


def get_corpus(index, namespace, ttl=600.0, clock=time.monotonic):
    """Build the corpus once and reuse it. It is rebuilt after `ttl` seconds, so a
    re-ingest shows up without restarting the server. A failed load is not cached."""
    with _cache_lock:
        entry = _cache.get(namespace)
        if entry and clock() - entry[0] < ttl:
            return entry[1]
        corpus = Corpus(load_chunks(index, namespace))
        _cache[namespace] = (clock(), corpus)
        return corpus


def clear_corpus_cache():
    with _cache_lock:
        _cache.clear()


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


# ---------------------------------------------------------------- fusion

def result_key(result):
    """Stable identity of a chunk: its id, or (if some record has none) its text."""
    return result.get("id") or ("text", normalise_text(result.get("text")))


def rrf_fuse(dense, sparse, k=60):
    """Reciprocal Rank Fusion. Each list gives a chunk 1 / (k + rank) points (rank starts
    at 1); a chunk found by both lists gets both. Only RANKS are used, never the raw
    scores, because cosine similarity (about 0 to 1) and BM25 (0 to 10 or more) are on
    different scales and cannot be added fairly.

    Chunks are matched by id, so one chunk found twice appears once. The original scores
    and ranks stay on each result (dense_score, dense_rank, bm25_score, bm25_rank) and the
    fused points are in rrf_score.
    """
    merged = {}
    for name, results in (("dense", dense), ("bm25", sparse)):
        for rank, r in enumerate(results, start=1):
            key = result_key(r)
            entry = merged.get(key)
            if entry is None:
                entry = merged[key] = {
                    "dense_score": None, "dense_rank": None, "bm25_score": None, "bm25_rank": None,
                    **r, "rrf_score": 0.0,
                }
            else:
                for field, value in r.items():            # fill gaps (e.g. missing text)
                    if entry.get(field) in (None, "") and value not in (None, ""):
                        entry[field] = value
            entry["rrf_score"] += 1.0 / (k + rank)
            entry[f"{name}_rank"] = rank
            entry[f"{name}_score"] = r.get(f"{name}_score")
    return sorted(
        merged.values(),
        key=lambda e: (-e["rrf_score"], e.get("dense_rank") or math.inf, str(e.get("id"))),
    )


def dedupe(results):
    """Drop repeats, keeping the best-ranked copy: same id, or identical text."""
    seen_ids, seen_texts, kept = set(), set(), []
    for r in results:
        text = normalise_text(r.get("text"))
        if r.get("id") in seen_ids or (text and text in seen_texts):
            continue
        seen_ids.add(r.get("id"))
        if text:
            seen_texts.add(text)
        kept.append(r)
    return kept


# ---------------------------------------------------------------- reranking

@lru_cache(maxsize=2)
def get_cross_encoder(model_name):
    """Load the cross-encoder once. Imported here so nothing else pays for it."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, device="cpu")


def rerank(query, candidates, model_name):
    """Score each (question, chunk) pair together and sort best first. Ties keep their
    incoming order. Raises if the model cannot load or run; the caller decides what to do."""
    if not candidates:
        return []
    model = get_cross_encoder(model_name)
    scores = model.predict([(query, c.get("text") or "") for c in candidates])
    ranked = [{**c, "rerank_score": float(s)} for c, s in zip(candidates, scores)]
    ranked.sort(key=lambda r: -r["rerank_score"])
    return ranked