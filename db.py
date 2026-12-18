import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

# Each entry upgrades the database by one version. Never edit an old entry: add a new one.
MIGRATIONS = [
    # version 1: the original three tables
    """
    CREATE TABLE IF NOT EXISTS queries (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        request_id  TEXT    NOT NULL UNIQUE,
        created_at  TEXT    NOT NULL,
        question    TEXT    NOT NULL,
        answer      TEXT    NOT NULL,
        refused     INTEGER NOT NULL CHECK (refused IN (0, 1)),
        latency_ms  INTEGER NOT NULL
    );

    CREATE TABLE IF NOT EXISTS query_sources (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id  INTEGER NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
        source    TEXT    NOT NULL,
        heading   TEXT,
        page      INTEGER,
        score     REAL    NOT NULL
    );

    CREATE TABLE IF NOT EXISTS feedback (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id    INTEGER NOT NULL UNIQUE REFERENCES queries(id) ON DELETE CASCADE,
        rating      INTEGER NOT NULL CHECK (rating IN (-1, 1)),
        comment     TEXT,
        created_at  TEXT    NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_queries_created_at ON queries(created_at);
    CREATE INDEX IF NOT EXISTS idx_sources_query_id   ON query_sources(query_id);
    """,
    # version 2: remember which client asked, so only that client can rate the answer
    "ALTER TABLE queries ADD COLUMN client TEXT;",
]

_ready_paths = set()


def db_path():
    """Where the database file lives. Read each time so tests can point it elsewhere."""
    return os.getenv("DATABASE_PATH", "data/chatbot.db")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect():
    """Open a connection. The first time we see a database file, create its tables."""
    path = db_path()
    if path not in _ready_paths:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        setup = sqlite3.connect(path)
        try:
            setup.execute("PRAGMA journal_mode = WAL")   # readers do not block the writer
            version = setup.execute("PRAGMA user_version").fetchone()[0]
            for number in range(version, len(MIGRATIONS)):
                setup.executescript(MIGRATIONS[number])
                setup.execute(f"PRAGMA user_version = {number + 1}")   # remember how far we got
        finally:
            setup.close()
        _ready_paths.add(path)

    conn = sqlite3.connect(path, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")             # SQLite ignores foreign keys unless asked
    return conn


@contextmanager
def session():
    """One short transaction: saved if the block finishes, undone if it raises."""
    conn = connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def save_query(request_id, question, answer, sources, latency_ms, created_at=None, client=None):
    """Store one question and its answer, plus the policy sections used. Returns the row id."""
    with session() as conn:
        cursor = conn.execute(
            "INSERT INTO queries (request_id, created_at, question, answer, refused, latency_ms, client) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (request_id, created_at or _now(), question, answer, 0 if sources else 1, latency_ms, client),
        )
        query_id = cursor.lastrowid
        conn.executemany(
            "INSERT INTO query_sources (query_id, source, heading, page, score) VALUES (?, ?, ?, ?, ?)",
            [
                (query_id, s["source"], s.get("heading"),
                 int(s["page"]) if s.get("page") is not None else None, s["score"])
                for s in sources
            ],
        )
        return query_id


def save_feedback(request_id, rating, comment=None, client=None):
    """Store a thumbs up (1) or down (-1). Rating again replaces the earlier rating.
    Returns False if there is no such request, or if it belongs to a different client
    (we do not reveal which of the two it was)."""
    with session() as conn:
        row = conn.execute("SELECT id, client FROM queries WHERE request_id = ?", (request_id,)).fetchone()
        if row is None or (client is not None and row["client"] != client):
            return False
        conn.execute(
            "INSERT INTO feedback (query_id, rating, comment, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(query_id) DO UPDATE SET rating = excluded.rating, "
            "comment = excluded.comment, created_at = excluded.created_at",
            (row["id"], rating, comment, _now()),
        )
        return True


def get_query(request_id):
    """One stored question with its sources and rating, or None."""
    with session() as conn:
        row = conn.execute("SELECT * FROM queries WHERE request_id = ?", (request_id,)).fetchone()
        if row is None:
            return None
        sources = conn.execute(
            "SELECT source, heading, page, score FROM query_sources WHERE query_id = ? ORDER BY id",
            (row["id"],),
        ).fetchall()
        fb = conn.execute("SELECT rating, comment FROM feedback WHERE query_id = ?", (row["id"],)).fetchone()
        result = dict(row)
        result["sources"] = [dict(s) for s in sources]
        result["rating"] = fb["rating"] if fb else None
        result["comment"] = fb["comment"] if fb else None
        return result


def get_stats():
    """Totals for a quick health check of the product (no question text)."""
    with session() as conn:
        q = conn.execute(
            "SELECT COUNT(*) AS total, COALESCE(SUM(refused), 0) AS refused, AVG(latency_ms) AS avg_latency "
            "FROM queries"
        ).fetchone()
        f = conn.execute(
            "SELECT COALESCE(SUM(rating = 1), 0) AS up, COALESCE(SUM(rating = -1), 0) AS down FROM feedback"
        ).fetchone()
        return {
            "questions": q["total"],
            "refused": q["refused"],
            "avg_latency_ms": round(q["avg_latency"]) if q["avg_latency"] is not None else None,
            "thumbs_up": f["up"],
            "thumbs_down": f["down"],
        }


def recent_downvotes(limit=10):
    """The latest answers people marked as bad: the best list of things to fix."""
    with session() as conn:
        rows = conn.execute(
            "SELECT q.request_id, q.question, q.answer, f.comment "
            "FROM feedback f JOIN queries q ON q.id = f.query_id "
            "WHERE f.rating = -1 ORDER BY f.created_at DESC, f.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_older_than(days):
    """Retention: remove questions older than `days` days. Their sources and ratings go too."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with session() as conn:
        return conn.execute("DELETE FROM queries WHERE created_at < ?", (cutoff,)).rowcount


if __name__ == "__main__":
    print(f"Database: {db_path()}")
    for key, value in get_stats().items():
        print(f"{key:<16} {value}")
    bad = recent_downvotes()
    if bad:
        print("\nRecent thumbs-down answers:")
        for item in bad:
            print(f"- Q: {item['question']}\n  A: {item['answer']}\n  Comment: {item['comment']}\n")