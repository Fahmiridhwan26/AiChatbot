import argparse
import os
import json
from collections import defaultdict
from datetime import datetime

from openai import OpenAI, OpenAIError

from chunker import chunk_documents
from evaluate import ANSWERABLE, load_eval_set, results_path
from llm import ChatbotError, answer_question
from loader import load_all_documents
from store import get_index

# The judge is a separate LLM call. A different (or stronger) model than the chatbot's
# is better, because a model tends to like its own writing.
JUDGE_MODEL = "gpt-4o-mini"

ANSWER_JUDGE = """You are grading a company policy chatbot.
You get a QUESTION, the POLICY TEXT that holds the correct answer, the SOURCES the chatbot was shown, and the chatbot's ANSWER.

Reply with JSON only: {"reason": "<one or two sentences>", "faithful": true or false, "correct": true or false}

- faithful: every claim in the ANSWER is supported by the SOURCES. Any invented number or rule means false.
- correct: the ANSWER gives the information the POLICY TEXT provides for this question.
  If the question leaves out a detail that decides the answer (for example years of service),
  the ANSWER is correct when it either gives the one that applies or lists every possible outcome with what decides it.
  Saying "I don't know" when the POLICY TEXT answers the question is NOT correct."""

REFUSAL_JUDGE = """You are grading a company policy chatbot on a question the policy does NOT answer.
You get the QUESTION, the SOURCES the chatbot was shown, and the chatbot's ANSWER.

Reply with JSON only: {"reason": "<one or two sentences>", "refused": true or false}

- refused: true if the ANSWER says it does not know or that the information is not in the policy,
  and does not state a specific figure or rule about what the question asked.
- false if the ANSWER makes up a specific answer, or stretches a related rule into an answer."""


def find_gold_chunk(item, chunks):
    """The chunk that holds the correct answer (the one with the must_contain phrase)."""
    phrase = item.get("must_contain")
    for chunk in chunks:
        if phrase and phrase in chunk["text"]:
            return chunk
    return None


def format_sources(sources):
    return "\n\n".join(f"[{s['heading'] or s['source']}]\n{s['text']}" for s in sources)


def ask_judge(client, system_prompt, user_prompt):
    """Call the judge and return its JSON verdict, or None if anything goes wrong."""
    try:
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,                                # same input, same verdict
            response_format={"type": "json_object"},      # forces valid JSON
        )
        return json.loads(response.choices[0].message.content)
    except (OpenAIError, json.JSONDecodeError) as e:
        print(f"  Judge call failed: {e}")
        return None


def judge_item(client, item, answer, sources, gold):
    """Score one chatbot answer. Returns a dictionary describing the verdict."""
    verdict = {"passed": None, "reason": "", "faithful": None, "correct": None, "refused": None}

    if answer.startswith("Error"):
        verdict["reason"] = "the chatbot returned an error, so nothing to judge"
        return verdict

    # Off-topic: the cutoff should block it before any LLM is called. No judge needed.
    if item["type"] == "off_topic":
        verdict["refused"] = not sources
        verdict["passed"] = verdict["refused"]
        verdict["reason"] = "blocked by the cutoff" if verdict["passed"] else "passed the cutoff and reached the LLM"
        return verdict

    # Near-topic: retrieval may find related text; the LLM must refuse.
    if item["type"] == "near_topic":
        if not sources:
            verdict.update(refused=True, passed=True, reason="blocked by the cutoff")
            return verdict
        result = ask_judge(
            client, REFUSAL_JUDGE,
            f"QUESTION: {item['question']}\n\nSOURCES:\n{format_sources(sources)}\n\nANSWER: {answer}",
        )
        if result is None:
            verdict["reason"] = "judge failed"
            return verdict
        verdict.update(refused=bool(result.get("refused")), reason=result.get("reason", ""))
        verdict["passed"] = verdict["refused"]
        return verdict

    # Answerable: the bot must be faithful to its sources AND correct against the policy.
    if not sources:
        verdict.update(faithful=True, correct=False, passed=False,
                       reason="refused by the cutoff, but the policy answers this")
        return verdict
    result = ask_judge(
        client, ANSWER_JUDGE,
        f"QUESTION: {item['question']}\n\nPOLICY TEXT:\n{gold['text']}\n\n"
        f"SOURCES:\n{format_sources(sources)}\n\nANSWER: {answer}",
    )
    if result is None:
        verdict["reason"] = "judge failed"
        return verdict
    verdict.update(faithful=bool(result.get("faithful")), correct=bool(result.get("correct")),
                   reason=result.get("reason", ""))
    verdict["passed"] = verdict["faithful"] and verdict["correct"]
    return verdict


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Judge the chatbot's real answers")
    parser.add_argument("types", nargs="*", help="run only these question types (default: all)")
    parser.add_argument("--eval-set", default="eval_set.json", help="which question file to run")
    args = parser.parse_args()

    eval_set_path = os.path.join(BASE_DIR, args.eval_set)
    eval_set = load_eval_set(eval_set_path)
    if not eval_set:
        raise SystemExit("No test questions to run.")

    # Optional: python judge_eval.py conditional near_topic   (run only those types)
    if args.types:
        eval_set = [item for item in eval_set if item["type"] in args.types]
    if not os.getenv("OPENAI_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv()

    chunks = chunk_documents(load_all_documents(os.path.join(BASE_DIR, "docs")))
    index = get_index()
    client = OpenAI()

    print(f"Judging {len(eval_set)} questions (chatbot: llm.py, judge: {JUDGE_MODEL})\n")
    records = []
    for item in eval_set:
        try:
            answer, sources = answer_question(item["question"], index)
        except ChatbotError as e:
            answer, sources = f"Error: {e}", []   
        gold = find_gold_chunk(item, chunks) if item["type"] in ANSWERABLE else None
        verdict = judge_item(client, item, answer, sources, gold)

        status = {True: "PASS", False: "FAIL", None: "ERROR"}[verdict["passed"]]
        print(f"{status} | {item['type']:<11} | {item['question']}")
        print(f"       answer: {answer[:160]}{'...' if len(answer) > 160 else ''}")
        if verdict["passed"] is not True:
            print(f"       why: {verdict['reason']}")
        records.append({"question": item["question"], "type": item["type"], "answer": answer,
                        "sources": [s["heading"] for s in sources], **verdict})

    # Summary, grouped by question type
    by_type = defaultdict(list)
    for r in records:
        by_type[r["type"]].append(r)

    print("\n--- Summary ---")
    for kind, group in by_type.items():
        passed = sum(r["passed"] is True for r in group)
        errors = sum(r["passed"] is None for r in group)
        extra = f" ({errors} errors, not scored)" if errors else ""
        print(f"{kind:<12}: {passed}/{len(group)}{extra}")
    answerable = [r for r in records if r["type"] in ANSWERABLE and r["faithful"] is not None]
    if answerable:
        print(f"Faithful answers (answerable): {sum(r['faithful'] for r in answerable)}/{len(answerable)}")
        print(f"Correct answers (answerable):  {sum(bool(r['correct']) for r in answerable)}/{len(answerable)}")

    output_path = results_path(eval_set_path, "judge_results")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"time": datetime.now().isoformat(timespec="seconds"), "judge_model": JUDGE_MODEL,
                   "results": records}, f, indent=2)
    print(f"\nSaved details to {os.path.basename(output_path)}")