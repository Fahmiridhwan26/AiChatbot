import logging

import pytest
from fastapi.testclient import TestClient

import api
import auth
import db

SOURCE = {"source": "p.pdf", "heading": "Dental", "page": 3, "text": "RM300 per year.", "score": 0.61}
QUESTION = {"question": "What is the dental limit?"}


@pytest.fixture
def calls(monkeypatch):
    """Replace the chatbot with a stand-in that counts how often it is used."""
    seen = []

    def fake(question, index):
        seen.append(question)
        return "RM300 per year.", [SOURCE]

    monkeypatch.setattr(api, "answer_question", fake)
    api.app.dependency_overrides[api.index_dependency] = lambda: object()
    yield seen
    api.app.dependency_overrides.clear()


@pytest.fixture
def anonymous():
    return TestClient(api.app)


# ---------- Authentication: who are you? ----------

@pytest.mark.parametrize("method, path", [
    ("post", "/ask"), ("post", "/feedback"), ("get", "/admin/stats"), ("get", "/admin/downvotes"),
])
def test_protected_endpoints_reject_a_missing_key(anonymous, calls, method, path):
    response = getattr(anonymous, method)(path, **({"json": QUESTION} if method == "post" else {}))
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "ApiKey"


def test_a_wrong_key_is_rejected_and_never_echoed_back(anonymous, calls):
    response = anonymous.post("/ask", json=QUESTION, headers={"X-API-Key": "super-secret-guess"})
    assert response.status_code == 401
    assert "super-secret-guess" not in response.text


def test_a_valid_key_is_accepted(anonymous, calls, user_headers):
    assert anonymous.post("/ask", json=QUESTION, headers=user_headers).status_code == 200


def test_health_stays_public(anonymous):
    assert anonymous.get("/health").status_code == 200


def test_an_unauthenticated_request_never_reaches_the_chatbot(anonymous, calls):
    anonymous.post("/ask", json=QUESTION)
    assert calls == []                      # no Pinecone search, no OpenAI cost


def test_auth_is_checked_before_the_input_is(anonymous, calls):
    response = anonymous.post("/ask", json={"question": "x"})       # invalid AND anonymous
    assert response.status_code == 401


def test_with_no_keys_configured_nobody_gets_in(monkeypatch, anonymous, calls, user_headers):
    monkeypatch.delenv("API_KEYS")
    assert anonymous.post("/ask", json=QUESTION, headers=user_headers).status_code == 401


def test_malformed_key_entries_are_skipped_not_trusted(monkeypatch):
    monkeypatch.setenv("API_KEYS", "good:user:abc123,nokey,bad:superuser:xyz,:user:nothing,ok:admin:def456")
    names = sorted(client.name for client in auth.get_clients().values())
    assert names == ["good", "ok"]


def test_raw_keys_are_never_held_in_memory(monkeypatch):
    monkeypatch.setenv("API_KEYS", "a:user:plainsecretvalue")
    assert "plainsecretvalue" not in auth.get_clients()           # only the hash is a key
    assert all("plainsecretvalue" not in digest for digest in auth.get_clients())


def test_failed_logins_are_logged_without_the_key(anonymous, calls, caplog):
    caplog.set_level(logging.WARNING)
    anonymous.post("/ask", json=QUESTION, headers={"X-API-Key": "super-secret-guess"})
    messages = " ".join(r.getMessage() + str(r.__dict__) for r in caplog.records)
    assert "auth_failed" in messages
    assert "super-secret-guess" not in messages


# ---------- Authorization: are you allowed? ----------

def test_a_normal_user_cannot_use_admin_endpoints(anonymous, user_headers):
    assert anonymous.get("/admin/stats", headers=user_headers).status_code == 403
    assert anonymous.get("/admin/downvotes", headers=user_headers).status_code == 403


def test_an_admin_can_read_stats(anonymous, calls, user_headers, admin_headers):
    anonymous.post("/ask", json=QUESTION, headers=user_headers)
    response = anonymous.get("/admin/stats", headers=admin_headers)
    assert response.status_code == 200
    assert response.json()["questions"] == 1
    assert set(response.json()) == {"questions", "refused", "avg_latency_ms", "thumbs_up", "thumbs_down"}   # totals only


def test_an_admin_can_read_the_downvote_list(anonymous, calls, user_headers, admin_headers):
    request_id = anonymous.post("/ask", json=QUESTION, headers=user_headers).json()["request_id"]
    anonymous.post("/feedback", json={"request_id": request_id, "rating": "down", "comment": "vague"},
                   headers=user_headers)
    bad = anonymous.get("/admin/downvotes", headers=admin_headers).json()
    assert [b["comment"] for b in bad] == ["vague"]


def test_downvote_limit_is_validated(anonymous, admin_headers):
    assert anonymous.get("/admin/downvotes?limit=0", headers=admin_headers).status_code == 422
    assert anonymous.get("/admin/downvotes?limit=101", headers=admin_headers).status_code == 422


def test_only_the_client_that_asked_can_rate_an_answer(anonymous, calls, user_headers, other_user_headers):
    request_id = anonymous.post("/ask", json=QUESTION, headers=user_headers).json()["request_id"]
    rating = {"request_id": request_id, "rating": "down"}
    assert anonymous.post("/feedback", json=rating, headers=other_user_headers).status_code == 404
    assert db.get_query(request_id)["rating"] is None
    assert anonymous.post("/feedback", json=rating, headers=user_headers).status_code == 200


# ---------- Rate limiting ----------

class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_the_limiter_blocks_after_the_limit_and_says_how_long_to_wait():
    clock = FakeClock()
    limiter = auth.RateLimiter(limit=3, window=60, clock=clock)
    assert [limiter.check("a") for _ in range(3)] == [0, 0, 0]
    wait = limiter.check("a")
    assert 1 <= wait <= 61


def test_the_limiter_allows_calls_again_once_the_window_has_passed():
    clock = FakeClock()
    limiter = auth.RateLimiter(limit=2, window=60, clock=clock)
    limiter.check("a")
    limiter.check("a")
    assert limiter.check("a") > 0
    clock.now += 61
    assert limiter.check("a") == 0


def test_each_client_has_its_own_allowance():
    limiter = auth.RateLimiter(limit=1, window=60, clock=FakeClock())
    assert limiter.check("a") == 0
    assert limiter.check("a") > 0
    assert limiter.check("b") == 0


def test_the_api_returns_429_with_retry_after(monkeypatch, anonymous, calls, user_headers):
    monkeypatch.setattr(auth, "limiter", auth.RateLimiter(limit=2, window=60))
    codes = [anonymous.post("/ask", json=QUESTION, headers=user_headers).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    blocked = anonymous.post("/ask", json=QUESTION, headers=user_headers)
    assert int(blocked.headers["Retry-After"]) >= 1
    assert len(calls) == 2                                   # the blocked call never reached the chatbot


def test_health_is_not_rate_limited(monkeypatch, anonymous):
    monkeypatch.setattr(auth, "limiter", auth.RateLimiter(limit=1, window=60))
    assert all(anonymous.get("/health").status_code == 200 for _ in range(5))