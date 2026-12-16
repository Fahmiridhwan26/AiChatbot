import json
import sys


def percentile(sorted_values, p):
    """The value below which p% of the numbers fall (simple version)."""
    if not sorted_values:
        return None
    position = round((p / 100) * (len(sorted_values) - 1))
    return sorted_values[position]


def read_events(path):
    """Read a log file where every line is one JSON object. Bad lines are skipped."""
    events = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def summarise(events):
    asks = [e for e in events if e.get("event") == "request_finished" and e.get("path") == "/ask"]
    durations = sorted(e["duration_ms"] for e in asks)
    statuses = {}
    for e in asks:
        statuses[e["status"]] = statuses.get(e["status"], 0) + 1

    llm_calls = [e for e in events if e.get("event") == "llm_call"]
    refused = sum(1 for e in events if e.get("event") == "refused_by_cutoff")
    prompt_tokens = sum(e.get("prompt_tokens") or 0 for e in llm_calls)
    completion_tokens = sum(e.get("completion_tokens") or 0 for e in llm_calls)
    retrievals = sorted(e["retrieval_ms"] for e in events if e.get("event") == "retrieval")
    llm_times = sorted(e["llm_ms"] for e in llm_calls)

    return {
        "ask_requests": len(asks),
        "status_codes": statuses,
        "latency_ms_p50": percentile(durations, 50),
        "latency_ms_p95": percentile(durations, 95),
        "retrieval_ms_p50": percentile(retrievals, 50),
        "llm_ms_p50": percentile(llm_times, 50),
        "llm_calls": len(llm_calls),
        "refused_by_cutoff": refused,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "avg_tokens_per_llm_call": round((prompt_tokens + completion_tokens) / len(llm_calls)) if llm_calls else None,
    }


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "logs/app.log"
    try:
        result = summarise(read_events(path))
    except FileNotFoundError:
        raise SystemExit(f"No log file at {path}. Start the API and ask a few questions first.")
    for key, value in result.items():
        print(f"{key:<24} {value}")