"""Ongoing sync from the public Letterboxd diary RSS feed."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass

import feedparser
import httpx

log = logging.getLogger(__name__)


@dataclass
class DiaryEntry:
    guid: str
    tmdb_id: int
    title: str
    year: int | None
    rating: float | None
    watched_date: str | None


def feed_url(username: str) -> str:
    return f"https://letterboxd.com/{username}/rss/"


def parse_feed(content: str | bytes) -> list[DiaryEntry]:
    """Diary entries from the feed, oldest first. List items (no tmdb:movieId) are skipped."""
    parsed = feedparser.parse(content)
    entries = []
    for e in parsed.entries:
        tmdb_id = e.get("tmdb_movieid")
        guid = e.get("id") or e.get("guid")
        if not tmdb_id or not guid:
            continue
        try:
            rating = float(e["letterboxd_memberrating"]) if e.get("letterboxd_memberrating") else None
        except ValueError:
            rating = None
        try:
            year = int(e.get("letterboxd_filmyear")) if e.get("letterboxd_filmyear") else None
        except ValueError:
            year = None
        entries.append(
            DiaryEntry(
                guid=guid,
                tmdb_id=int(tmdb_id),
                title=e.get("letterboxd_filmtitle") or e.get("title") or "?",
                year=year,
                rating=rating,
                watched_date=e.get("letterboxd_watcheddate") or None,
            )
        )
    entries.sort(key=lambda d: d.watched_date or "")
    return entries


def upsert_entries(conn: sqlite3.Connection, entries: list[DiaryEntry]) -> int:
    """Apply diary entries. Idempotent: each GUID is applied at most once. Returns # new entries."""
    new = 0
    for d in entries:
        if conn.execute("SELECT 1 FROM rss_seen WHERE guid=?", (d.guid,)).fetchone():
            continue
        # Placeholder row so the film shows up before enrichment fills in the details.
        conn.execute(
            "INSERT OR IGNORE INTO movies(tmdb_id, title, year, detailed) VALUES (?, ?, ?, 0)",
            (d.tmdb_id, d.title, d.year),
        )
        # GUIDs are unique per diary entry; free it if another film somehow holds it.
        conn.execute("UPDATE ratings SET letterboxd_guid=NULL WHERE letterboxd_guid=? AND tmdb_id<>?", (d.guid, d.tmdb_id))
        conn.execute(
            """
            INSERT INTO ratings(tmdb_id, rating, watched_date, source, letterboxd_guid)
            VALUES (?, ?, ?, 'rss', ?)
            ON CONFLICT(tmdb_id) DO UPDATE SET
                -- A newer diary entry (e.g. a rewatch) wins; an unrated rewatch keeps the old rating.
                rating = COALESCE(excluded.rating, ratings.rating),
                watched_date = MAX(COALESCE(ratings.watched_date, ''), COALESCE(excluded.watched_date, '')),
                source = 'rss',
                letterboxd_guid = excluded.letterboxd_guid,
                updated_at = datetime('now')
            """,
            (d.tmdb_id, d.rating, d.watched_date, d.guid),
        )
        conn.execute("INSERT INTO rss_seen(guid, tmdb_id) VALUES (?, ?)", (d.guid, d.tmdb_id))
        new += 1
    conn.commit()
    return new


def sync(conn: sqlite3.Connection, username: str, *, client: httpx.Client | None = None) -> tuple[int, list[int]]:
    """Fetch the feed and upsert. Returns (# new entries, tmdb ids touched)."""
    http = client or httpx.Client(timeout=20, follow_redirects=True, headers={"User-Agent": "snob-recommender/0.1"})
    resp = http.get(feed_url(username))
    resp.raise_for_status()
    entries = parse_feed(resp.content)
    new = upsert_entries(conn, entries)
    log.info("RSS: %d entries in feed, %d new", len(entries), new)
    return new, sorted({d.tmdb_id for d in entries})
