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


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    """Every test gets its own empty database, so tests never touch real data."""
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))