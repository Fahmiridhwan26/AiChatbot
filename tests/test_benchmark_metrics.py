import pytest

from benchmark_retrieval import (first_relevant_rank, label_questions, latency_summary,
                                 mean_reciprocal_rank, recall_at)


def test_first_relevant_rank():
    assert first_relevant_rank(["a", "b", "c"], {"b", "c"}) == 2
    assert first_relevant_rank(["a"], {"z"}) is None
    assert first_relevant_rank([], {"z"}) is None


def test_recall_and_mrr_on_a_small_example():
    ranks = [1, 3, None, 2]
    assert recall_at(ranks, 1) == 0.25
    assert recall_at(ranks, 3) == 0.75
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)
    assert recall_at([], 3) == 0.0 and mean_reciprocal_rank([]) == 0.0


def test_latency_summary_mean_and_p95():
    stats = latency_summary(list(range(1, 101)))
    assert stats["mean_ms"] == 50.5 and stats["p95_ms"] == 95


def test_questions_are_labelled_from_the_phrase_or_from_explicit_ids():
    chunks = [{"id": "c1", "text": "RM250 per night"}, {"id": "c2", "text": "RM25 for lunch"}]
    eval_set = [
        {"question": "hotel?", "type": "direct", "must_contain": "RM250 per night"},
        {"question": "x?", "type": "direct", "relevant_ids": ["c2"]},
        {"question": "typo?", "type": "direct", "must_contain": "not in the policy"},
        {"question": "pizza?", "type": "off_topic"},
    ]
    labelled, warnings = label_questions(eval_set, chunks)
    assert [q["relevant_ids"] for q in labelled[:2]] == [["c1"], ["c2"]]
    assert len(labelled) == 3 and len(warnings) == 1       # the typo question is skipped and reported