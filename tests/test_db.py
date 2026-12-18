import sqlite3
from contextlib import closing

import pytest

import db

SOURCES = [
    {"source": "p.pdf", "heading": "Dental", "page": 3.0, "score": 0.61},
    {"source": "p.pdf", "heading": "Medical", "page": 2, "score": 0.44},
]


def test_a_saved_question_comes_back_with_its_sources():
    db.save_query("aaaaaaaaaaaa", "Dental limit?", "RM300 per year.", SOURCES, 850)
    saved = db.get_query("aaaaaaaaaaaa")
    assert saved["question"] == "Dental limit?"
    assert saved["answer"] == "RM300 per year."
    assert saved["refused"] == 0
    assert [s["heading"] for s in saved["sources"]] == ["Dental", "Medical"]
    assert saved["sources"][0]["page"] == 3            # 3.0 stored as the whole number 3
    assert saved["rating"] is None


def test_an_answer_without_sources_is_marked_refused():
    db.save_query("bbbbbbbbbbbb", "Capital of France?", "I don't know.", [], 5)
    assert db.get_query("bbbbbbbbbbbb")["refused"] == 1


def test_unknown_request_id_returns_nothing():
    assert db.get_query("000000000000") is None


def test_request_ids_must_be_unique():
    db.save_query("aaaaaaaaaaaa", "q", "a", [], 1)
    with pytest.raises(sqlite3.IntegrityError):
        db.save_query("aaaaaaaaaaaa", "q again", "a", [], 1)


def test_feedback_is_stored_and_a_second_rating_replaces_the_first():
    db.save_query("aaaaaaaaaaaa", "q", "a", SOURCES, 1)
    assert db.save_feedback("aaaaaaaaaaaa", 1) is True
    assert db.save_feedback("aaaaaaaaaaaa", -1, "wrong number") is True
    saved = db.get_query("aaaaaaaaaaaa")
    assert saved["rating"] == -1
    assert saved["comment"] == "wrong number"
    with closing(db.connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1   # still one row


def test_feedback_for_an_unknown_request_is_refused():
    assert db.save_feedback("000000000000", 1) is False


def test_the_database_itself_rejects_an_invalid_rating():
    db.save_query("aaaaaaaaaaaa", "q", "a", [], 1)
    with closing(db.connect()) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO feedback (query_id, rating, created_at) VALUES (1, 5, 'now')")


def test_stats_count_questions_refusals_and_ratings():
    db.save_query("aaaaaaaaaaaa", "q1", "a", SOURCES, 100)
    db.save_query("bbbbbbbbbbbb", "q2", "I don't know.", [], 300)
    db.save_query("cccccccccccc", "q3", "a", SOURCES, 200)
    db.save_feedback("aaaaaaaaaaaa", 1)
    db.save_feedback("cccccccccccc", -1)
    assert db.get_stats() == {
        "questions": 3, "refused": 1, "avg_latency_ms": 200, "thumbs_up": 1, "thumbs_down": 1,
    }


def test_stats_on_an_empty_database():
    assert db.get_stats()["questions"] == 0
    assert db.get_stats()["avg_latency_ms"] is None


def test_recent_downvotes_lists_only_bad_answers():
    db.save_query("aaaaaaaaaaaa", "good one", "a", [], 1)
    db.save_query("bbbbbbbbbbbb", "bad one", "a", [], 1)
    db.save_feedback("aaaaaaaaaaaa", 1)
    db.save_feedback("bbbbbbbbbbbb", -1, "not helpful")
    bad = db.recent_downvotes()
    assert [b["question"] for b in bad] == ["bad one"]
    assert bad[0]["comment"] == "not helpful"


def test_retention_deletes_old_questions_and_everything_attached_to_them():
    db.save_query("oldoldoldold"[:12], "old q", "a", SOURCES, 1, created_at="2020-01-01T00:00:00+00:00")
    db.save_feedback("oldoldoldold"[:12], 1)
    db.save_query("newnewnewnew"[:12], "new q", "a", SOURCES, 1)
    assert db.delete_older_than(30) == 1
    assert db.get_query("oldoldoldold"[:12]) is None
    assert db.get_query("newnewnewnew"[:12]) is not None
    with closing(db.connect()) as conn:       # the cascade removed the attached rows too
        assert conn.execute("SELECT COUNT(*) FROM query_sources").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0


def test_hostile_text_is_stored_as_plain_text_not_run_as_sql():
    nasty = "x'); DROP TABLE queries; --"
    db.save_query("aaaaaaaaaaaa", nasty, "a", [], 1)
    assert db.get_query("aaaaaaaaaaaa")["question"] == nasty
    assert db.get_stats()["questions"] == 1            # the table still exists


def test_an_old_database_is_upgraded_without_losing_data(tmp_path, monkeypatch):
    # Build a database the way stage 3 did: version 0, no "client" column
    old_path = str(tmp_path / "old.db")
    with closing(sqlite3.connect(old_path)) as conn:
        conn.executescript(db.MIGRATIONS[0])
        conn.execute(
            "INSERT INTO queries (request_id, created_at, question, answer, refused, latency_ms) "
            "VALUES ('oldoldoldold', '2026-01-01T00:00:00+00:00', 'old q', 'old a', 0, 5)"
        )
        conn.commit()

    monkeypatch.setenv("DATABASE_PATH", old_path)
    saved = db.get_query("oldoldoldold")                 # opening it runs the migration
    assert saved["question"] == "old q"                  # the old row survived
    assert saved["client"] is None                       # the new column exists
    with closing(db.connect()) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)


def test_only_the_client_that_asked_can_rate_the_answer():
    db.save_query("aaaaaaaaaaaa", "q", "a", [], 1, client="alice")
    assert db.save_feedback("aaaaaaaaaaaa", 1, client="bob") is False
    assert db.get_query("aaaaaaaaaaaa")["rating"] is None
    assert db.save_feedback("aaaaaaaaaaaa", 1, client="alice") is True