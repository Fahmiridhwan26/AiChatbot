"""Tests for the retrieval pipeline. No Pinecone, no embedding model, no cross-encoder:
a fake index, a fake embedder and a fake cross-encoder stand in for them."""
from types import SimpleNamespace

import numpy as np
import pytest
from pinecone.exceptions import PineconeException

import hybrid
import llm
import retriever
from retriever import RetrievalConfig, retrieve, retrieve_with_trace

# id -> (heading, text, vector). Vectors are 2-D so the cosine scores are easy to follow.
RECORDS = {
    "hotel":  ("Travel", "Travel: Hotel accommodation is limited to RM250 per night on business trips.", [1.0, 0.0]),
    "meals":  ("Travel", "Travel: Meals on a business trip are capped at RM25 for lunch.", [0.9, 0.4]),
    "leave":  ("Annual Leave", "Annual Leave: Employees receive 12 days of annual leave per calendar year.", [0.0, 1.0]),
    "sick":   ("Sick Leave", "Sick Leave: Employees receive 14 days of paid sick leave.", [0.1, 1.0]),
    "phish":  ("IT Security", "IT Security: Report suspected phishing emails to the IT helpdesk.", [-1.0, 0.2]),
}


class FakeIndex:
    """Pretends to be a Pinecone index. `dense_ranking` is the order query() answers in."""

    def __init__(self, dense_ranking, records=RECORDS, fail_query=False, fail_list=False, strip_metadata=()):
        self.dense_ranking, self.records = dense_ranking, records
        self.fail_query, self.fail_list, self.strip_metadata = fail_query, fail_list, set(strip_metadata)
        self.query_calls, self.list_calls = [], 0

    def _meta(self, record_id):
        if record_id in self.strip_metadata:
            return None
        heading, text, _ = self.records[record_id]
        return {"source": "policy.pdf", "heading": heading, "page": 2.0, "text": text}

    def query(self, vector, top_k, namespace, include_metadata):
        self.query_calls.append(top_k)
        if self.fail_query:
            raise PineconeException("pinecone is down")
        matches = [SimpleNamespace(id=i, score=score, metadata=self._meta(i)) for i, score in self.dense_ranking[:top_k]]
        return SimpleNamespace(matches=matches)

    def list(self, namespace):
        self.list_calls += 1
        if self.fail_list:
            raise PineconeException("list failed")
        yield list(self.records)

    def fetch(self, ids, namespace):
        return SimpleNamespace(vectors={
            i: SimpleNamespace(id=i, values=self.records[i][2], metadata=self._meta(i)) for i in ids
        })


class FakeCrossEncoder:
    """Scores a pair by how many words the question and the chunk share."""

    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().replace(":", " ").replace(".", " ").split())) for q, t in pairs]


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    hybrid.clear_corpus_cache()
    monkeypatch.setattr(retriever, "embed_texts", lambda texts: np.array([[1.0, 0.0]] * len(texts)))
    monkeypatch.setattr(hybrid, "get_cross_encoder", lambda name: FakeCrossEncoder())


DENSE = [("meals", 0.80), ("hotel", 0.70), ("leave", 0.10)]


def cfg(**kw):
    return RetrievalConfig(**kw)


# ------------------------------------------------------------------ configuration

def test_defaults_reproduce_the_original_pipeline():
    config = RetrievalConfig()
    assert config.mode == "dense" and config.rerank is False


def test_settings_come_from_environment_variables(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "Hybrid")
    monkeypatch.setenv("RRF_K", "30")
    monkeypatch.setenv("RERANK", "true")
    monkeypatch.setenv("RERANK_MIN_SCORE", "-1.5")
    config = RetrievalConfig.from_env()
    assert (config.mode, config.rrf_k, config.rerank, config.rerank_min_score) == ("hybrid", 30, True, -1.5)


@pytest.mark.parametrize("name,value", [("RETRIEVAL_MODE", "semantic"), ("RRF_K", "lots"), ("RRF_K", "0")])
def test_bad_settings_fail_loudly(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        RetrievalConfig.from_env()


# ------------------------------------------------------------------ dense retrieval

def test_dense_mode_is_the_original_behaviour():
    index = FakeIndex(DENSE, fail_list=True)           # if BM25 were touched, this would blow up
    results = retrieve("hotel limit", index, top_k=2, config=cfg(mode="dense"))
    assert [r["id"] for r in results] == ["meals", "hotel"]
    assert [r["score"] for r in results] == [0.80, 0.70]
    assert index.query_calls == [2]                      # asked Pinecone for exactly top_k, as before
    assert index.list_calls == 0


# ------------------------------------------------------------------ BM25

def test_tokenizer_drops_filler_splits_numbers_and_fixes_plurals():
    assert hybrid.tokenize("What are the RM250 hotel limits?") == ["rm", "250", "hotel", "limit"]
    assert hybrid.tokenize("RM 250") == hybrid.tokenize("RM250")
    assert hybrid.tokenize("days") == hybrid.tokenize("day")


def test_bm25_matches_the_formula_by_hand():
    docs = [["hotel", "night"], ["lunch"]]
    bm25 = hybrid.BM25(docs, k1=1.5, b=0.75)
    idf = np.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 1.5))
    assert bm25.scores(["hotel"]) == pytest.approx([expected, 0.0])


def test_bm25_finds_the_exact_keyword():
    results = retrieve("phishing", FakeIndex(DENSE), top_k=2, config=cfg(mode="bm25"))
    assert [r["id"] for r in results] == ["phish"]
    assert results[0]["bm25_score"] > 0 and results[0]["score"] == results[0]["bm25_score"]


def test_bm25_returns_nothing_when_no_word_matches():
    assert retrieve("capital of France", FakeIndex(DENSE), top_k=2, config=cfg(mode="bm25")) == []


# ------------------------------------------------------------------ RRF and deduplication

def r(rid, **extra):
    return {"id": rid, "text": f"text of {rid}", **extra}


def test_rrf_rewards_chunks_both_lists_found_and_keeps_the_original_scores():
    dense = [r("a", dense_score=0.9, dense_rank=1), r("b", dense_score=0.8, dense_rank=2)]
    sparse = [r("b", bm25_score=7.0), r("c", bm25_score=3.0)]
    fused = hybrid.rrf_fuse(dense, sparse, k=60)
    assert [x["id"] for x in fused] == ["b", "a", "c"]          # b is in both lists
    b = fused[0]
    assert b["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert (b["dense_score"], b["dense_rank"], b["bm25_score"], b["bm25_rank"]) == (0.8, 2, 7.0, 1)
    assert fused[2]["dense_score"] is None                       # c was only found by BM25


def test_rrf_never_returns_the_same_chunk_twice():
    fused = hybrid.rrf_fuse([r("a"), r("a")], [r("a")])
    assert [x["id"] for x in fused] == ["a"]


def test_the_rrf_constant_changes_the_scores():
    low = hybrid.rrf_fuse([r("a")], [], k=1)[0]["rrf_score"]
    high = hybrid.rrf_fuse([r("a")], [], k=100)[0]["rrf_score"]
    assert low == pytest.approx(1 / 2) and high == pytest.approx(1 / 101)


def test_rrf_with_empty_lists():
    assert hybrid.rrf_fuse([], []) == []
    assert [x["id"] for x in hybrid.rrf_fuse([], [r("a")])] == ["a"]


def test_dedupe_removes_same_id_and_identical_text_keeping_the_best_ranked():
    items = [r("a"), {"id": "b", "text": "Text  of A"}, r("a"), r("c")]
    assert [x["id"] for x in hybrid.dedupe(items)] == ["a", "c"]    # "b" repeats a's text


def test_hybrid_ranks_by_fusion_and_adds_the_cosine_for_bm25_only_hits():
    # dense likes meals/hotel; BM25 uniquely finds "phish" for this question
    index = FakeIndex(DENSE)
    results, trace = retrieve_with_trace("suspected phishing emails", index, top_k=3, config=cfg(mode="hybrid"))
    by_id = {x["id"]: x for x in results}
    assert "phish" in by_id and by_id["phish"]["bm25_rank"] == 1 and by_id["phish"]["dense_rank"] is None
    assert by_id["phish"]["dense_score"] == pytest.approx(-1.0 / np.sqrt(1.04))   # cosine of [1,0] and [-1,0.2]
    assert by_id["phish"]["score"] == by_id["phish"]["dense_score"]               # the refusal cutoff still works
    assert trace["mode_used"] == "hybrid" and trace["fallbacks"] == []
    assert index.query_calls == [10]                       # hybrid asks Pinecone for its candidate pool


# ------------------------------------------------------------------ reranking

def test_the_cross_encoder_reorders_the_candidates():
    index = FakeIndex(DENSE)
    plain = retrieve("RM250 hotel night", index, top_k=2, config=cfg(mode="dense"))
    reranked = retrieve("RM250 hotel night", index, top_k=2, config=cfg(mode="dense", rerank=True))
    assert plain[0]["id"] == "meals"
    assert reranked[0]["id"] == "hotel"                       # shares more words with the question
    assert reranked[0]["rerank_score"] >= reranked[1]["rerank_score"]
    assert reranked[0]["dense_score"] == 0.70                 # the original score is still there


def test_a_rerank_threshold_removes_weak_chunks_instead_of_filling_the_context():
    index = FakeIndex(DENSE)
    results = retrieve("hotel", index, top_k=2, config=cfg(rerank=True, rerank_min_score=1))
    assert [x["id"] for x in results] == ["hotel"]            # "meals" shares no word with "hotel"


def test_a_failing_reranker_falls_back_to_the_fused_order(monkeypatch):
    def broken(name):
        raise OSError("model files missing")
    monkeypatch.setattr(hybrid, "get_cross_encoder", broken)
    results, trace = retrieve_with_trace("hotel", FakeIndex(DENSE), top_k=2, config=cfg(rerank=True))
    assert [x["id"] for x in results] == ["meals", "hotel"]
    assert trace["fallbacks"] == ["rerank_failed"] and trace["rerank_used"] is False


# ------------------------------------------------------------------ empty results, missing metadata, failures

def test_no_results_gives_an_empty_list_in_every_mode():
    for mode in ("dense", "bm25", "hybrid"):
        assert retrieve("zzz qqq", FakeIndex([]), top_k=2, config=cfg(mode=mode, rerank=True)) == []


def test_a_match_without_metadata_still_gets_a_safe_shape():
    results = retrieve("x", FakeIndex([("hotel", 0.5)], strip_metadata=["hotel"]), top_k=1)
    assert results[0]["source"] == "unknown" and results[0]["text"] == "" and results[0]["heading"] is None


def test_chunks_without_text_are_skipped_by_bm25_but_hybrid_still_works():
    index = FakeIndex(DENSE, strip_metadata=["leave"])
    results, trace = retrieve_with_trace("hotel", index, top_k=2, config=cfg(mode="hybrid"))
    assert hybrid.get_corpus(index, retriever.NAMESPACE).skipped == 1
    assert results[0]["id"] in ("hotel", "meals") and trace["fallbacks"] == []


def test_a_pinecone_failure_during_the_vector_search_is_raised_not_hidden():
    with pytest.raises(PineconeException):
        retrieve("hotel", FakeIndex(DENSE, fail_query=True), top_k=2, config=cfg(mode="hybrid"))


def test_if_the_bm25_corpus_cannot_be_loaded_we_fall_back_to_dense_search():
    results, trace = retrieve_with_trace("hotel", FakeIndex(DENSE, fail_list=True), top_k=2, config=cfg(mode="hybrid"))
    assert [x["id"] for x in results] == ["meals", "hotel"]
    assert trace["mode_used"] == "dense" and trace["fallbacks"] == ["bm25_unavailable"]


def test_the_corpus_is_loaded_once_and_reused():
    index = FakeIndex(DENSE)
    for _ in range(3):
        retrieve("hotel", index, top_k=2, config=cfg(mode="hybrid"))
    assert index.list_calls == 1


def test_the_corpus_is_reloaded_after_the_ttl():
    index, now = FakeIndex(DENSE), [0.0]
    hybrid.get_corpus(index, "ns", ttl=10, clock=lambda: now[0])
    now[0] = 5
    hybrid.get_corpus(index, "ns", ttl=10, clock=lambda: now[0])
    now[0] = 11
    hybrid.get_corpus(index, "ns", ttl=10, clock=lambda: now[0])
    assert index.list_calls == 2


# ------------------------------------------------------------------ citations and the cutoff

def test_results_keep_everything_the_citations_need_and_no_vectors():
    results = retrieve("hotel", FakeIndex(DENSE), top_k=2, config=cfg(mode="hybrid", rerank=True))
    for item in results:
        assert {"source", "heading", "page", "text", "score"} <= set(item)
        assert "vector" not in item and "values" not in item
        assert item["source"] == "policy.pdf" and item["heading"]


class FakeOpenAI:
    def __init__(self):
        self.chat = self
        self.completions = self
        self.prompts = []

    def create(self, **kwargs):
        self.prompts.append(kwargs["messages"][1]["content"])
        message = type("M", (), {"content": "RM250 per night."})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


def test_low_relevance_chunks_are_not_sent_to_the_llm_and_sources_survive(monkeypatch):
    # "phish" is a keyword hit but its cosine is far below the cutoff, so it must not reach the model
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    fake = FakeOpenAI()
    monkeypatch.setattr(llm, "OpenAI", lambda: fake)
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: retrieve(q, FakeIndex(DENSE), top_k, cfg(mode="hybrid")))
    answer, sources = llm.answer_question("phishing hotel", index=None)
    assert all(s["score"] >= llm.min_score for s in sources)
    assert "phishing emails" not in fake.prompts[0]
    assert sources and sources[0]["heading"] == "Travel" and sources[0]["page"] == 2.0   # citation fields intact


def test_everything_below_the_cutoff_still_refuses_without_calling_the_llm(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(llm, "OpenAI", lambda: pytest.fail("the LLM must not be called"))
    monkeypatch.setattr(llm, "retrieve", lambda q, index, top_k: retrieve(q, FakeIndex([("leave", 0.05)]), top_k, cfg(mode="hybrid")))
    assert llm.answer_question("capital of France", index=None) == ("I don't know.", [])