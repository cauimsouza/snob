"""Fetch TMDB metadata into `movies` and build the candidate pool."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date
from typing import Iterable

from .tmdb import TMDB, TMDBError

log = logging.getLogger(__name__)

TOP_CAST = 8
SHORT_COUNTRY = {"United States of America": "USA", "United States": "USA", "United Kingdom": "UK",
                 "Soviet Union": "USSR"}


def _year(release_date: str | None) -> int | None:
    try:
        return int(release_date[:4]) if release_date else None
    except ValueError:
        return None


def upsert_basic(conn: sqlite3.Connection, result: dict, genre_names: dict[int, str]) -> None:
    """Insert/refresh a movie from a TMDB list/search result (no credits/keywords)."""
    genres = [genre_names[g] for g in result.get("genre_ids", []) if g in genre_names]
    conn.execute(
        """
        INSERT INTO movies(tmdb_id, title, original_title, year, overview, genres,
                           vote_average, vote_count, popularity, poster_path)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(tmdb_id) DO UPDATE SET
            vote_average=excluded.vote_average, vote_count=excluded.vote_count,
            popularity=excluded.popularity, poster_path=COALESCE(excluded.poster_path, movies.poster_path)
        """,
        (
            result["id"],
            result.get("title") or result.get("original_title") or "?",
            result.get("original_title"),
            _year(result.get("release_date")),
            result.get("overview"),
            json.dumps(genres),
            result.get("vote_average"),
            result.get("vote_count"),
            result.get("popularity"),
            result.get("poster_path"),
        ),
    )


def parse_details(d: dict) -> dict:
    crew = d.get("credits", {}).get("crew", [])
    cast = sorted(d.get("credits", {}).get("cast", []), key=lambda c: c.get("order", 999))
    directors = [c["name"] for c in crew if c.get("job") == "Director"]
    keywords = [k["name"] for k in d.get("keywords", {}).get("keywords", [])]
    return {
        "tmdb_id": d["id"],
        "title": d.get("title") or d.get("original_title") or "?",
        "original_title": d.get("original_title"),
        "year": _year(d.get("release_date")),
        "overview": d.get("overview"),
        "genres": json.dumps([g["name"] for g in d.get("genres", [])]),
        "director": ", ".join(dict.fromkeys(directors)) or None,
        "countries": json.dumps([SHORT_COUNTRY.get(c["name"], c["name"]) for c in d.get("production_countries", [])]),
        "cast": json.dumps([c["name"] for c in cast[:TOP_CAST]]),
        "keywords": json.dumps(keywords),
        "runtime": d.get("runtime"),
        "vote_average": d.get("vote_average"),
        "vote_count": d.get("vote_count"),
        "popularity": d.get("popularity"),
        "poster_path": d.get("poster_path"),
    }


def upsert_details(conn: sqlite3.Connection, details: dict) -> None:
    m = parse_details(details)
    prev = conn.execute("SELECT detailed, overview FROM movies WHERE tmdb_id=?", (m["tmdb_id"],)).fetchone()
    if prev and (not prev["detailed"] or prev["overview"] != m["overview"]):
        # The embedding text (overview + keywords) changed: re-embed on the next `snob embed`.
        conn.execute("DELETE FROM movie_vectors WHERE tmdb_id=?", (m["tmdb_id"],))
    cols = list(m)
    quoted = [f'"{c}"' for c in cols]
    updates = ", ".join(f'"{c}"=excluded."{c}"' for c in cols if c != "tmdb_id")
    conn.execute(
        f"""INSERT INTO movies({", ".join(quoted)}, detailed, updated_at)
            VALUES ({", ".join("?" * len(cols))}, 1, datetime('now'))
            ON CONFLICT(tmdb_id) DO UPDATE SET {updates}, detailed=1, updated_at=datetime('now')""",
        [m[c] for c in cols],
    )


def ensure_movie(conn: sqlite3.Connection, tmdb: TMDB | None, tmdb_id: int) -> bool:
    """Make sure a film has full details in `movies` (fetching them if needed). False if unknown."""
    row = conn.execute("SELECT detailed, countries FROM movies WHERE tmdb_id=?", (tmdb_id,)).fetchone()
    if row and row["detailed"] and row["countries"] is not None:
        return True
    if tmdb is not None:
        try:
            upsert_details(conn, tmdb.movie(tmdb_id))
            conn.commit()
            return True
        except TMDBError as e:
            log.warning("details for %s: %s", tmdb_id, e)
    return row is not None


# How often film details are re-fetched. Recent and upcoming films are still being filled in on TMDB
# (summaries, posters, cast) and their ratings move; older films barely change.
RECENT_YEARS = 2          # released this year or in the previous two
RECENT_REFRESH_DAYS = 30
OLD_REFRESH_DAYS = 365
MAX_REFRESH_PER_RUN = 500  # spreads the yearly refreshes out instead of all on one night


def films_to_enrich(conn: sqlite3.Connection, *, today: date | None = None,
                    max_refresh: int = MAX_REFRESH_PER_RUN) -> list[int]:
    """Rated, candidate and feedback films that have no details yet (all of them), plus films whose
    details are due for a refresh (up to `max_refresh`, longest-unrefreshed first)."""
    cutoff_year = (today or date.today()).year - RECENT_YEARS
    wanted = """SELECT tmdb_id FROM ratings UNION SELECT tmdb_id FROM candidates UNION SELECT tmdb_id FROM feedback"""
    missing = [r[0] for r in conn.execute(
        f"""SELECT w.tmdb_id FROM ({wanted}) w LEFT JOIN movies m USING (tmdb_id)
            WHERE m.tmdb_id IS NULL OR m.detailed = 0 OR m.countries IS NULL"""
    )]
    due = [r[0] for r in conn.execute(
        f"""SELECT m.tmdb_id FROM movies m JOIN ({wanted}) w USING (tmdb_id)
            WHERE m.detailed = 1 AND m.countries IS NOT NULL
              AND m.updated_at <= datetime('now', CASE WHEN m.year IS NOT NULL AND m.year < ?
                                                       THEN '-{OLD_REFRESH_DAYS} days'
                                                       ELSE '-{RECENT_REFRESH_DAYS} days' END)
            ORDER BY m.updated_at LIMIT ?""",
        (cutoff_year, max_refresh),
    )]
    return missing + due


def enrich(conn: sqlite3.Connection, tmdb: TMDB, ids: Iterable[int] | None = None) -> int:
    """Fetch full details (credits, keywords, countries) for the given ids, or for the films
    films_to_enrich() picks: everything without details, and films due for a refresh."""
    if ids is None:
        ids = films_to_enrich(conn)
    ids = list(ids)
    done = 0
    for i, tmdb_id in enumerate(ids, 1):
        try:
            upsert_details(conn, tmdb.movie(tmdb_id))
            done += 1
        except TMDBError as e:
            log.warning("enrich %s failed: %s", tmdb_id, e)
        if i % 100 == 0:
            conn.commit()
            log.info("enriched %d/%d", i, len(ids))
    conn.commit()
    return done


def build_candidate_pool(
    conn: sqlite3.Connection,
    tmdb: TMDB,
    *,
    top_rated_pages: int = 250,
    popular_pages: int = 50,
    rec_pages: int = 2,
    like_threshold: float = 4.0,
) -> dict[str, int]:
    """Top-rated + popular lists, plus /recommendations for every film rated >= like_threshold.

    TMDB list pages hold 20 films, so the defaults give roughly 5k + 1k + (recs of favourites).
    """
    genre_names = tmdb.genres()
    counts = {"top_rated": 0, "popular": 0, "tmdb_rec": 0}

    def add(results: list[dict], source: str, seed: int = 0) -> None:
        for r in results:
            if r.get("adult"):
                continue
            upsert_basic(conn, r, genre_names)
            cur = conn.execute(
                "INSERT OR IGNORE INTO candidates(tmdb_id, source, seed_id) VALUES (?, ?, ?)", (r["id"], source, seed)
            )
            counts[source] += cur.rowcount

    for source, fetch, pages in (("top_rated", tmdb.top_rated, top_rated_pages), ("popular", tmdb.popular, popular_pages)):
        for page in range(1, pages + 1):
            try:
                data = fetch(page)
            except TMDBError as e:
                log.warning("%s page %d: %s", source, page, e)
                break
            add(data.get("results", []), source)
            if page >= data.get("total_pages", 0):
                break
        conn.commit()

    liked = [r[0] for r in conn.execute("SELECT tmdb_id FROM ratings WHERE rating >= ?", (like_threshold,))]
    for i, seed in enumerate(liked, 1):
        for page in range(1, rec_pages + 1):
            try:
                data = tmdb.recommendations(seed, page)
            except TMDBError as e:
                log.warning("recommendations for %s: %s", seed, e)
                break
            add(data.get("results", []), "tmdb_rec", seed)
            if page >= data.get("total_pages", 0):
                break
        if i % 50 == 0:
            conn.commit()
            log.info("recommendations: %d/%d seeds", i, len(liked))
    conn.commit()
    return counts
