"""Compare four retrieval set-ups on your evaluation questions, using the real Pinecone index
and the real models. Run it from the faq-chatbot folder:

    uv run python benchmark_retrieval.py
    uv run python benchmark_retrieval.py --repeats 5      # more timing samples
    uv run python benchmark_retrieval.py --eval-set my_harder_questions.json

"Relevant" chunk ids come from the eval set: an item can list "relevant_ids", otherwise they
are the chunks whose text contains the item's "must_contain" phrase (the same rule
evaluate.py uses). Questions of type off_topic / near_topic have no relevant chunk.
"""
import argparse
import json
import os
import time
from datetime import datetime

from log_summary import percentile

ANSWERABLE = ("direct", "paraphrase", "conditional")
KS = (1, 3, 5)
CONTEXT_K = 2            # the chatbot sends this many chunks to the LLM (llm.py: top_k=2)


# ---------------------------------------------------------------- metrics (pure, tested)

def first_relevant_rank(ranked_ids, relevant_ids):
    """1-based position of the first relevant chunk, or None if it is not in the list."""
    for position, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            return position
    return None


def recall_at(ranks, k):
    """Share of questions whose relevant chunk is in the top k. (One relevant chunk per
    question in this eval set, so this is also the hit rate.)"""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mean_reciprocal_rank(ranks):
    """Average of 1/rank (0 when not found). 1.0 means the right chunk is always first."""
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def latency_summary(milliseconds):
    ordered = sorted(milliseconds)
    return {
        "mean_ms": round(sum(ordered) / len(ordered), 1) if ordered else None,
        "p95_ms": round(percentile(ordered, 95), 1) if ordered else None,
    }


def build_configs(base):
    """The four set-ups to compare. `base` supplies the shared settings (RRF constant, models...)."""
    from dataclasses import replace
    return {
        "1. dense (original)":      replace(base, mode="dense", rerank=False, rerank_min_score=None),
        "2. BM25 only":             replace(base, mode="bm25", rerank=False, rerank_min_score=None),
        "3. hybrid (RRF)":          replace(base, mode="hybrid", rerank=False, rerank_min_score=None),
        "4. hybrid + cross-encoder": replace(base, mode="hybrid", rerank=True, rerank_min_score=None),
    }


# ---------------------------------------------------------------- running

def label_questions(eval_set, local_chunks):
    """Attach relevant_ids to every answerable question. Returns (questions, warnings)."""
    labelled, warnings = [], []
    for item in eval_set:
        item = dict(item)
        if item["type"] in ANSWERABLE:
            if not item.get("relevant_ids"):
                phrase = item.get("must_contain", "")
                item["relevant_ids"] = [c["id"] for c in local_chunks if phrase and phrase in c["text"]]
            if not item["relevant_ids"]:
                warnings.append(f"no relevant chunk found, question skipped: {item['question']}")
                continue
        labelled.append(item)
    return labelled, warnings


def run_config(name, config, questions, index, repeats, min_score):
    from retriever import retrieve_with_trace
    ranks, latencies, context_hits, gated_hits, refused = [], [], 0, 0, 0
    answerable_n = off_topic_n = 0
    relevant_rerank, off_topic_rerank = [], []
    has_cosine_gate = config.mode != "bm25"

    for item in questions:
        relevant = set(item.get("relevant_ids", []))
        for attempt in range(repeats):
            started = time.perf_counter()
            results, trace = retrieve_with_trace(item["question"], index, top_k=max(KS), config=config)
            latencies.append((time.perf_counter() - started) * 1000)
            if attempt:                       # repeats only add timing samples
                continue
            if trace["mode_used"] != config.mode or (config.rerank and not trace["rerank_used"]):
                raise SystemExit(f"{name}: the pipeline fell back ({trace['fallbacks']}), so the numbers would be wrong. "
                                 f"Fix that first (see the log message).")
            ids = [r["id"] for r in results]
            context = results[:CONTEXT_K]
            if item["type"] in ANSWERABLE:
                answerable_n += 1
                rank = first_relevant_rank(ids, relevant)
                ranks.append(rank)
                context_hits += rank is not None and rank <= CONTEXT_K
                gated_hits += any(r["id"] in relevant and r["score"] >= min_score for r in context)
                if rank is not None and config.rerank:
                    relevant_rerank.append(results[rank - 1]["rerank_score"])
            elif item["type"] == "off_topic":
                off_topic_n += 1
                refused += not any(r["score"] >= min_score for r in context)
                if config.rerank and results:
                    off_topic_rerank.append(max(r["rerank_score"] for r in results))

    row = {
        "config": name,
        **{f"recall@{k}": round(recall_at(ranks, k), 3) for k in KS},
        "mrr": round(mean_reciprocal_rank(ranks), 3),
        "context_hit_rate": round(context_hits / answerable_n, 3) if answerable_n else None,
        "gated_hit_rate": round(gated_hits / answerable_n, 3) if answerable_n and has_cosine_gate else None,
        "off_topic_refused": f"{refused}/{off_topic_n}" if has_cosine_gate else "n/a",
        **latency_summary(latencies),
    }
    if config.rerank:
        row["rerank_scores"] = {
            "lowest_for_a_relevant_chunk": round(min(relevant_rerank), 3) if relevant_rerank else None,
            "highest_for_an_off_topic_question": round(max(off_topic_rerank), 3) if off_topic_rerank else None,
        }
    return row


def markdown_table(rows):
    header = "| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | Hit rate (top 2, above cutoff) | Off-topic refused | Mean ms | P95 ms |"
    lines = [header, "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        gated = r["gated_hit_rate"] if r["gated_hit_rate"] is not None else f"{r['context_hit_rate']} (no cutoff)"
        lines.append(f"| {r['config']} | {r['recall@1']} | {r['recall@3']} | {r['recall@5']} | {r['mrr']} | "
                     f"{gated} | {r['off_topic_refused']} | {r['mean_ms']} | {r['p95_ms']} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", default="eval_set.json")
    parser.add_argument("--repeats", type=int, default=3, help="runs per question for timing (default 3)")
    args = parser.parse_args()

    from chunker import chunk_documents
    from llm import min_score
    from loader import load_all_documents
    from retriever import DEFAULT_CONFIG
    from store import get_index

    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, args.eval_set), encoding="utf-8") as f:
        eval_set = json.load(f)
    local_chunks = chunk_documents(load_all_documents(os.path.join(base_dir, "docs")))
    questions, warnings = label_questions(eval_set, local_chunks)
    for w in warnings:
        print("WARNING:", w)

    index = get_index()
    answerable = sum(q["type"] in ANSWERABLE for q in questions)
    print(f"{answerable} answerable and {len(questions) - answerable} other questions, "
          f"{len(local_chunks)} chunks, cutoff {min_score}, {args.repeats} timing runs each\n")

    # Warm up: the first call loads models and the BM25 corpus, which is a one-off cost, not per-question latency.
    for config in build_configs(DEFAULT_CONFIG).values():
        from retriever import retrieve
        retrieve("warm up question", index, top_k=2, config=config)

    rows = []
    for name, config in build_configs(DEFAULT_CONFIG).items():
        print(f"running {name} ...")
        rows.append(run_config(name, config, questions, index, args.repeats, min_score))

    table = markdown_table(rows)
    print("\n" + table + "\n")
    for r in rows:
        if "rerank_scores" in r:
            print("Cross-encoder scores (use these to choose RERANK_MIN_SCORE):", r["rerank_scores"])

    report = {"time": datetime.now().isoformat(timespec="seconds"), "min_score": min_score,
              "rrf_k": DEFAULT_CONFIG.rrf_k, "rerank_model": DEFAULT_CONFIG.rerank_model,
              "questions": len(questions), "rows": rows}
    with open(os.path.join(base_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(base_dir, "benchmark_results.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print("Saved benchmark_results.json and benchmark_results.md")


if __name__ == "__main__":
    main()