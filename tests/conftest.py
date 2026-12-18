import sys
import types

import pytest

# The real embedder loads a ~90 MB model when imported. Unit tests should be fast and
# should not need that model, so we register a fake "embedder" before anything imports it.
fake_embedder = types.ModuleType("embedder")


def _not_allowed(texts):
    raise AssertionError("A test tried to use the real embedding model. Stub retrieve() instead.")


fake_embedder.embed_texts = _not_allowed
sys.modules["embedder"] = fake_embedder

USER_KEY = "test-user-key-aaaaaaaa"
OTHER_USER_KEY = "test-other-user-key-bbbbbbbb"
ADMIN_KEY = "test-admin-key-cccccccc"


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    """Every test gets its own empty database, so tests never touch real data."""
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))


@pytest.fixture(autouse=True)
def test_api_keys(monkeypatch):
    """Every test gets the same three known keys and a fresh rate limiter."""
    monkeypatch.setenv("API_KEYS", f"tester:user:{USER_KEY},other:user:{OTHER_USER_KEY},boss:admin:{ADMIN_KEY}")
    import auth
    auth.limiter.reset()


@pytest.fixture
def user_headers():
    return {"X-API-Key": USER_KEY}


@pytest.fixture
def other_user_headers():
    return {"X-API-Key": OTHER_USER_KEY}


@pytest.fixture
def admin_headers():
    return {"X-API-Key": ADMIN_KEY}