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
# (summaries, cast, keywords); older films barely change. Votes, popularity and posters don't need a
# refresh: upsert_basic() updates them whenever the film shows up in a list the pool is built from.
RECENT_YEARS = 2            # released this year or in the previous two
RECENT_REFRESH_DAYS = 90
OLD_REFRESH_DAYS = 3 * 365
MAX_REFRESH_PER_RUN = 500   # spreads the refreshes out instead of all in one run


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


def enrich(conn: sqlite3.Connection, tmdb: TMDB, ids: Iterable[int] | None = None, *,
           max_refresh: int = MAX_REFRESH_PER_RUN) -> int:
    """Fetch full details (credits, keywords, countries) for the given ids, or for the films
    films_to_enrich() picks: everything without details, and up to `max_refresh` films due for a refresh."""
    if ids is None:
        ids = films_to_enrich(conn, max_refresh=max_refresh)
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


# A candidate that hasn't appeared in any list for this long is dropped from the pool, so films that
# were popular once don't stay (and keep being refreshed) for good. Favourites' TMDB recommendations
# are re-read from the cache on every weekly run, so they stay as long as the film is a favourite.
CANDIDATE_MAX_AGE_DAYS = 60


class _Pool:
    """Adds list results to `movies` and `candidates`, counting new pool entries per source."""

    def __init__(self, conn: sqlite3.Connection, tmdb: TMDB):
        self.conn = conn
        self.genre_names = tmdb.genres()
        self.counts = {"top_rated": 0, "popular": 0, "tmdb_rec": 0}

    def add(self, results: list[dict], source: str, seed: int = 0) -> None:
        for r in results:
            if r.get("adult"):
                continue
            upsert_basic(self.conn, r, self.genre_names)
            key = (r["id"], source, seed)
            cur = self.conn.execute("INSERT OR IGNORE INTO candidates(tmdb_id, source, seed_id) VALUES (?, ?, ?)", key)
            if cur.rowcount:
                self.counts[source] += 1
            else:
                self.conn.execute(
                    "UPDATE candidates SET last_seen=datetime('now') WHERE tmdb_id=? AND source=? AND seed_id=?", key
                )


def _fetch_pages(fetch, pages: int, label: str):
    """Yield each page's results until `pages`, the last page, or an error."""
    for page in range(1, pages + 1):
        try:
            data = fetch(page)
        except TMDBError as e:
            log.warning("%s page %d: %s", label, page, e)
            return
        yield data.get("results", [])
        if page >= data.get("total_pages", 0):
            return


def _add_recommendations(pool: _Pool, tmdb: TMDB, seeds: list[int], rec_pages: int) -> None:
    for i, seed in enumerate(seeds, 1):
        for results in _fetch_pages(lambda p: tmdb.recommendations(seed, p), rec_pages, f"recommendations for {seed}"):
            pool.add(results, "tmdb_rec", seed)
        if i % 50 == 0:
            pool.conn.commit()
            log.info("recommendations: %d/%d seeds", i, len(seeds))
    pool.conn.commit()


def favourites(conn: sqlite3.Connection, like_threshold: float = 4.0) -> list[int]:
    return [r[0] for r in conn.execute("SELECT tmdb_id FROM ratings WHERE rating >= ?", (like_threshold,))]


def new_favourites(conn: sqlite3.Connection, like_threshold: float = 4.0) -> list[int]:
    """Favourites whose TMDB recommendations aren't in the pool yet (e.g. rated since the last weekly run)."""
    return [r[0] for r in conn.execute(
        """SELECT tmdb_id FROM ratings r WHERE rating >= ?
           AND NOT EXISTS (SELECT 1 FROM candidates c WHERE c.source='tmdb_rec' AND c.seed_id=r.tmdb_id)""",
        (like_threshold,),
    )]


def add_recommendations(conn: sqlite3.Connection, tmdb: TMDB, seeds: list[int], *, rec_pages: int = 2) -> int:
    """Add TMDB's recommendations for the given films to the pool. Returns how many entries were new."""
    if not seeds:
        return 0
    pool = _Pool(conn, tmdb)
    _add_recommendations(pool, tmdb, seeds, rec_pages)
    return pool.counts["tmdb_rec"]


def prune_candidates(conn: sqlite3.Connection, max_age_days: int = CANDIDATE_MAX_AGE_DAYS) -> int:
    """Drop pool entries no list has returned for `max_age_days`. Their `movies` rows stay (your ratings,
    watchlist and dismissals keep theirs refreshed), but they're no longer scored or refreshed as candidates."""
    cur = conn.execute("DELETE FROM candidates WHERE last_seen < datetime('now', ?)", (f"-{max_age_days} days",))
    conn.commit()
    return cur.rowcount


def build_candidate_pool(
    conn: sqlite3.Connection,
    tmdb: TMDB,
    *,
    top_rated_pages: int = 250,
    popular_pages: int = 10,
    rec_pages: int = 2,
    like_threshold: float = 4.0,
    prune: bool = True,
) -> dict[str, int]:
    """Top-rated + popular lists, plus /recommendations for every film rated >= like_threshold, then
    drop pool entries that haven't appeared in any of them for CANDIDATE_MAX_AGE_DAYS.

    TMDB list pages hold 20 films, so the defaults give roughly 5k + 200 + (recs of favourites).
    Most pages come from the cache (see the ttls in tmdb.py): only expired ones cost a request.
    """
    pool = _Pool(conn, tmdb)
    for source, fetch, pages in (("top_rated", tmdb.top_rated, top_rated_pages), ("popular", tmdb.popular, popular_pages)):
        for results in _fetch_pages(fetch, pages, source):
            pool.add(results, source)
        conn.commit()
    _add_recommendations(pool, tmdb, favourites(conn, like_threshold), rec_pages)
    counts = dict(pool.counts)
    if prune:
        counts["pruned"] = prune_candidates(conn)
    return counts
