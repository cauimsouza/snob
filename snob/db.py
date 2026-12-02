"""SQLite schema and connection helpers (with the sqlite-vec extension loaded)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import sqlite_vec

EMBED_DIM = 384

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS movies (
    tmdb_id       INTEGER PRIMARY KEY,
    title         TEXT NOT NULL,
    original_title TEXT,
    year          INTEGER,
    overview      TEXT,
    genres        TEXT,          -- JSON list of names
    director      TEXT,          -- comma-separated if several
    countries     TEXT,          -- JSON list of production countries
    "cast"        TEXT,          -- JSON list of top-billed names
    keywords      TEXT,          -- JSON list
    runtime       INTEGER,
    vote_average  REAL,
    vote_count    INTEGER,
    popularity    REAL,
    poster_path   TEXT,
    detailed      INTEGER NOT NULL DEFAULT 0,  -- 1 once credits/keywords fetched
    updated_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS movie_vectors USING vec0(
    tmdb_id INTEGER PRIMARY KEY,
    embedding float[{EMBED_DIM}] distance_metric=cosine
);

CREATE TABLE IF NOT EXISTS ratings (
    tmdb_id          INTEGER PRIMARY KEY,
    rating           REAL,                 -- 0.5..5, NULL = watched but unrated
    watched_date     TEXT,
    source           TEXT NOT NULL CHECK (source IN ('csv', 'rss', 'app')),
    letterboxd_guid  TEXT UNIQUE,
    updated_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Every RSS diary GUID we've processed (a film can have several: rewatches).
CREATE TABLE IF NOT EXISTS rss_seen (
    guid      TEXT PRIMARY KEY,
    tmdb_id   INTEGER NOT NULL,
    seen_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Letterboxd film URI -> TMDB id, so CSV re-imports skip TMDB lookups and manual fixes stick.
CREATE TABLE IF NOT EXISTS letterboxd_map (
    letterboxd_uri TEXT PRIMARY KEY,
    tmdb_id        INTEGER NOT NULL,
    method         TEXT NOT NULL      -- exact | fuzzy | manual | rss
);

CREATE TABLE IF NOT EXISTS unmatched (
    letterboxd_uri TEXT PRIMARY KEY,
    name           TEXT,
    year           INTEGER,
    rating         REAL,
    reason         TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY,
    tmdb_id     INTEGER NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('seen', 'not_interested', 'want_to_watch')),
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS feedback_tmdb ON feedback(tmdb_id);

-- Candidate pool membership; seed_id is the rated film whose /recommendations produced it.
-- last_seen: when the film last appeared in that list (rows not seen for a while are pruned).
CREATE TABLE IF NOT EXISTS candidates (
    tmdb_id   INTEGER NOT NULL,
    source    TEXT NOT NULL,          -- top_rated | popular | tmdb_rec
    seed_id   INTEGER NOT NULL DEFAULT 0,
    last_seen TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (tmdb_id, source, seed_id)
);

CREATE TABLE IF NOT EXISTS recommendation_cache (
    id          INTEGER PRIMARY KEY,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    payload     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ask_cache (
    key         TEXT PRIMARY KEY,
    payload     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tmdb_cache (
    key         TEXT PRIMARY KEY,
    payload     TEXT NOT NULL,
    fetched_at  REAL NOT NULL,
    expires_at  REAL
);

CREATE TABLE IF NOT EXISTS meta (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
INSERT OR IGNORE INTO meta(key, value) VALUES ('data_version', '0');

-- Bump data_version whenever ratings or feedback change, so cached recommendations go stale.
CREATE TRIGGER IF NOT EXISTS ratings_ins AFTER INSERT ON ratings BEGIN
    UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'data_version'; END;
CREATE TRIGGER IF NOT EXISTS ratings_upd AFTER UPDATE OF rating ON ratings
    WHEN OLD.rating IS NOT NEW.rating BEGIN
    UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'data_version'; END;
CREATE TRIGGER IF NOT EXISTS ratings_del AFTER DELETE ON ratings BEGIN
    UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'data_version'; END;
CREATE TRIGGER IF NOT EXISTS feedback_ins AFTER INSERT ON feedback BEGIN
    UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'data_version'; END;
CREATE TRIGGER IF NOT EXISTS feedback_del AFTER DELETE ON feedback BEGIN
    UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'data_version'; END;
"""


def connect(path: Path | str, *, init: bool = True) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    if init:
        conn.executescript(SCHEMA)
        _migrate(conn)
        conn.commit()
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a database was created."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(movies)")}
    if "countries" not in cols:
        conn.execute("ALTER TABLE movies ADD COLUMN countries TEXT")
    if "last_seen" not in {r[1] for r in conn.execute("PRAGMA table_info(candidates)")}:
        # ALTER TABLE can't use a datetime('now') default: start existing rows from today instead.
        conn.execute("ALTER TABLE candidates ADD COLUMN last_seen TEXT")
        conn.execute("UPDATE candidates SET last_seen = datetime('now')")
    if "expires_at" not in {r[1] for r in conn.execute("PRAGMA table_info(tmdb_cache)")}:
        conn.execute("ALTER TABLE tmdb_cache ADD COLUMN expires_at REAL")  # NULL: fetched_at + ttl applies


def data_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT value FROM meta WHERE key='data_version'").fetchone()[0])


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def load_ratings(conn: sqlite3.Connection) -> dict[int, float | None]:
    return {r["tmdb_id"]: r["rating"] for r in conn.execute("SELECT tmdb_id, rating FROM ratings")}


def feedback_ids(conn: sqlite3.Connection, *kinds: str) -> set[int]:
    q = "SELECT DISTINCT tmdb_id FROM feedback"
    if kinds:
        q += f" WHERE kind IN ({','.join('?' * len(kinds))})"
    return {r[0] for r in conn.execute(q, kinds)}


def get_movie(conn: sqlite3.Connection, tmdb_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM movies WHERE tmdb_id=?", (tmdb_id,)).fetchone()
    return movie_row_to_dict(row) if row else None


def movie_row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key in ("genres", "cast", "keywords", "countries"):
        d[key] = json.loads(d[key]) if d.get(key) else []
    return d
