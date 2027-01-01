import argparse
import os
import json
from collections import defaultdict
from datetime import datetime

from chunker import chunk_documents
from loader import load_all_documents
from llm import min_score          # same cutoff the chatbot uses
from retriever import retrieve
from store import get_index

TOP_K = 2                          # same number of results the chatbot uses
ANSWERABLE = ("direct", "paraphrase", "conditional")


def load_eval_set(path):
    """Read the test questions from a JSON file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: file not found -> {path}")
        return []
    except json.JSONDecodeError as e:
        print(f"Error: {path} is not valid JSON -> {e}")
        return []


def results_path(eval_set_path, prefix):
    """Give each question file its own results file, so one run never overwrites another.
    eval_set.json -> eval_results.json, eval_set_unseen.json -> eval_results_unseen.json"""
    folder, name = os.path.split(eval_set_path)
    return os.path.join(folder, prefix + name.removeprefix("eval_set"))


def validate_eval_set(eval_set, chunks):
    """Test the test: every expected phrase must appear in exactly one chunk.
    Returns the number of problems found."""
    problems = 0
    for item in eval_set:
        if item["type"] not in ANSWERABLE:
            continue
        phrase = item.get("must_contain")
        if not phrase:
            print(f"  PROBLEM: no must_contain phrase for -> {item['question']}")
            problems += 1
            continue
        matches = [c["id"] for c in chunks if phrase in c["text"]]
        if len(matches) == 0:
            print(f"  PROBLEM: phrase not found in any chunk -> '{phrase}'")
            problems += 1
        elif len(matches) > 1:
            print(f"  PROBLEM: phrase found in {len(matches)} chunks (ambiguous) -> '{phrase}'")
            problems += 1
    return problems


def check_question(item, index):
    """Run one test question through retrieval and return what happened."""
    results = retrieve(item["question"], index, top_k=TOP_K)
    top_score = results[0]["score"] if results else 0.0
    top_heading = results[0]["heading"] if results else None

    outcome = {
        "question": item["question"],
        "type": item["type"],
        "top_score": top_score,
        "top_heading": top_heading,
        "rank": None,
        "found_score": None,
        "passed": None,
    }

    if item["type"] in ANSWERABLE:
        phrase = item.get("must_contain")
        for position, r in enumerate(results, start=1):
            if phrase and phrase in r["text"]:
                outcome["rank"] = position
                outcome["found_score"] = r["score"]
                break
        outcome["passed"] = outcome["rank"] is not None and outcome["found_score"] >= min_score

    elif item["type"] == "off_topic":
        outcome["passed"] = top_score < min_score     # nothing should pass the cutoff

    # near_topic questions are not scored here: retrieval will often find
    # related text, and it is the LLM's job to refuse. judge_eval.py checks that.

    return outcome


def describe(outcome):
    """A short explanation of the result for the printout."""
    if outcome["type"] in ANSWERABLE:
        if outcome["passed"]:
            return f"correct chunk at rank {outcome['rank']}"
        if outcome["rank"] is not None:
            return f"found at rank {outcome['rank']} but score {outcome['found_score']:.2f} is below the cutoff"
        return f"correct chunk NOT in top {TOP_K} (top result: {outcome['top_heading']})"
    if outcome["type"] == "off_topic":
        return "refused by the cutoff" if outcome["passed"] else f"NOT refused (top result: {outcome['top_heading']})"
    return f"not scored here (top result: {outcome['top_heading']})"


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Check retrieval against the live index")
    parser.add_argument("--eval-set", default="eval_set.json", help="which question file to run")
    args = parser.parse_args()

    eval_set_path = os.path.join(BASE_DIR, args.eval_set)
    eval_set = load_eval_set(eval_set_path)
    if not eval_set:
        raise SystemExit("No test questions to run.")

    print(f"Settings: top_k={TOP_K}, min_score={min_score}")

    # Step 1: check the test set itself against the local chunks (no Pinecone needed)
    local_chunks = chunk_documents(load_all_documents(os.path.join(BASE_DIR, "docs")))
    print(f"Checking {len(eval_set)} questions against {len(local_chunks)} local chunks...")
    if validate_eval_set(eval_set, local_chunks) == 0:
        print("  The evaluation set looks consistent.\n")
    else:
        print("  Fix the problems above first, or the results will be misleading.\n")

    # Step 2: run every question against the real Pinecone index
    index = get_index()
    outcomes = [check_question(item, index) for item in eval_set]

    for o in outcomes:
        status = {True: "PASS", False: "FAIL", None: "INFO"}[o["passed"]]
        print(f"{status} | {o['type']:<11} | score {o['top_score']:.2f} | {describe(o)}")
        print(f"       {o['question']}")

    # Step 3: summary, grouped by question type
    by_type = defaultdict(list)
    for o in outcomes:
        by_type[o["type"]].append(o)

    print("\n--- Summary ---")
    answerable = [o for o in outcomes if o["type"] in ANSWERABLE]
    print(f"Answerable questions, correct chunk found: {sum(o['passed'] for o in answerable)}/{len(answerable)}")
    print(f"Answerable questions, correct chunk ranked first: {sum(bool(o['passed']) and o['rank'] == 1 for o in answerable)}/{len(answerable)}")
    for kind in ANSWERABLE:
        group = by_type.get(kind, [])
        if group:
            print(f"  {kind:<12}: {sum(o['passed'] for o in group)}/{len(group)}")
    off = by_type.get("off_topic", [])
    if off:
        print(f"Off-topic correctly refused: {sum(o['passed'] for o in off)}/{len(off)}")
    near = by_type.get("near_topic", [])
    if near:
        above = sum(o["top_score"] >= min_score for o in near)
        print(f"Near-topic (not in the policy): {above}/{len(near)} scored above the cutoff, so the LLM must refuse them")

    # Step 4: save the results so different runs can be compared
    report = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "top_k": TOP_K,
        "min_score": min_score,
        "results": outcomes,
    }
    output_path = results_path(eval_set_path, "eval_results")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved details to {os.path.basename(output_path)}")