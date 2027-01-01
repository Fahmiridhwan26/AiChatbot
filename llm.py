import logging
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pinecone.exceptions import PineconeException

from retriever import retrieve
from store import get_index

load_dotenv()

logger = logging.getLogger("policy-llm")

model = "gpt-4o-mini"
min_score = 0.2

INSTRUCTION = """You are a helpful assistant that answers employee questions using ONLY the policy excerpts provided.

Rules:
1. If the excerpts answer the question, answer it directly and mention the section name.
2. If the answer depends on details the user did not give (for example years of service), do not refuse. Give every possible answer from the excerpts and say which detail decides it.
3. Only reply "I don't know." if the excerpts do not cover the topic at all.
Keep answers short and clear."""


class ChatbotError(Exception):
    """Something outside our code failed (Pinecone, OpenAI, missing key).
    Callers decide how to show it: the API turns it into HTTP 503."""


def build_prompt(question, results):
    excerpts = ""
    for i, r in enumerate(results, start=1):
        title = r["heading"] or r["source"]
        excerpts += f"[Excerpt {i}: {title}]\n{r['text']}\n\n"
    return f"Policy excerpts:\n\n{excerpts}Question: {question}\n\nAnswer:"


def answer_question(question, index):
    """Return (answer_text, sources_used). Raises ChatbotError if a service fails."""
    started = time.perf_counter()
    try:
        results = retrieve(question, index, top_k=2)
    except PineconeException as e:
        raise ChatbotError(f"Pinecone search failed: {e}") from e

    good = [r for r in results if r["score"] >= min_score]
    logger.info("retrieval", extra={
        "retrieval_ms": round((time.perf_counter() - started) * 1000),
        "top_score": round(max(r["score"] for r in results), 3) if results else None,
        "results": len(results),
        "above_cutoff": len(good),
        "question_chars": len(question),      # the length only, never the question itself
    })

    if not good:
        logger.info("refused_by_cutoff", extra={"min_score": min_score})
        return "I don't know.", []

    if not os.getenv("OPENAI_API_KEY"):
        raise ChatbotError("OPENAI_API_KEY is not set in the environment variables.")

    llm_started = time.perf_counter()
    try:
        client = OpenAI()
        prompt = build_prompt(question, good)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=300,
            timeout=8,
        )
        answer = response.choices[0].message.content.strip()
    except OpenAIError as e:
        raise ChatbotError(f"OpenAI request failed: {e}") from e

    usage = getattr(response, "usage", None)
    logger.info("llm_call", extra={
        "model": model,
        "llm_ms": round((time.perf_counter() - llm_started) * 1000),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    })
    return answer, good


if __name__ == "__main__":
    index = get_index()
    print("Ask a question (type 'quit' to stop)\n")

    while True:
        question = input("You: ")
        if question.lower() == "quit":
            break

        try:
            answer, sources = answer_question(question, index)
        except ChatbotError as e:
            print(f"\nSorry, something went wrong: {e}\n")
            continue

        print(f"\nAnswer: {answer}\n")
        if sources:
            print("Sources:")
            for s in sources:
                page = f", page {int(s['page'])}" if s["page"] is not None else ""
                print(f"- {s['heading'] or s['source']} ({s['source']}{page}) (score: {s['score']:.2f})")
        print()