import json

from log_summary import percentile, read_events, summarise


def test_percentile():
    assert percentile([10, 20, 30, 40, 100], 50) == 30
    assert percentile([10, 20, 30, 40, 100], 95) == 100
    assert percentile([], 50) is None


def test_summary_counts_requests_tokens_and_refusals(tmp_path):
    lines = [
        {"event": "request_finished", "path": "/ask", "status": 200, "duration_ms": 900},
        {"event": "request_finished", "path": "/ask", "status": 200, "duration_ms": 100},
        {"event": "request_finished", "path": "/ask", "status": 503, "duration_ms": 50},
        {"event": "request_finished", "path": "/health", "status": 200, "duration_ms": 1},
        {"event": "llm_call", "prompt_tokens": 100, "completion_tokens": 20, "llm_ms": 800},
        {"event": "refused_by_cutoff"},
    ]
    path = tmp_path / "app.log"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json at all\n", encoding="utf-8")

    result = summarise(read_events(path))
    assert result["ask_requests"] == 3                  # /health is not counted
    assert result["status_codes"] == {200: 2, 503: 1}
    assert result["prompt_tokens"] == 100
    assert result["refused_by_cutoff"] == 1
    assert result["avg_tokens_per_llm_call"] == 120