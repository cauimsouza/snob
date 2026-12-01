"""Your film diary, managed in the app: watched / rated / watchlist / not interested.

Ratings set here are written with source='app' and always win over imported Letterboxd data.
(A later Letterboxd RSS entry for the same film would still update it: latest action wins.)
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

RATING_CHOICES = [x / 2 for x in range(1, 11)]


@dataclass
class FilmStatus:
    tmdb_id: int
    watched: bool = False
    rating: float | None = None
    watched_date: str | None = None
    on_watchlist: bool = False
    not_interested: bool = False


def status(conn: sqlite3.Connection, tmdb_id: int) -> FilmStatus:
    s = FilmStatus(tmdb_id)
    row = conn.execute("SELECT rating, watched_date FROM ratings WHERE tmdb_id=?", (tmdb_id,)).fetchone()
    if row:
        s.watched, s.rating, s.watched_date = True, row["rating"], row["watched_date"]
    kinds = {r[0] for r in conn.execute("SELECT kind FROM feedback WHERE tmdb_id=?", (tmdb_id,))}
    s.on_watchlist = "want_to_watch" in kinds and not s.watched
    s.not_interested = "not_interested" in kinds
    return s


def statuses(conn: sqlite3.Connection, ids: list[int]) -> dict[int, FilmStatus]:
    return {i: status(conn, i) for i in ids}


def check_rating(value: float) -> float:
    if value not in RATING_CHOICES:
        raise ValueError("rating must be 0.5-5 in half stars")
    return value


def set_watched(conn: sqlite3.Connection, tmdb_id: int, rating: float | None = None, *, keep_rating: bool = False,
                watched_date: str | None = None) -> None:
    """Mark as watched (today, unless already dated) and optionally set the rating.

    keep_rating=True leaves an existing rating alone (for "Watched" without choosing stars)."""
    if rating is not None:
        check_rating(rating)
    rating_sql = "ratings.rating" if keep_rating else "excluded.rating"
    conn.execute(
        f"""INSERT INTO ratings(tmdb_id, rating, watched_date, source) VALUES (?, ?, COALESCE(?, date('now')), 'app')
            ON CONFLICT(tmdb_id) DO UPDATE SET
                rating = {rating_sql},
                watched_date = COALESCE(?, ratings.watched_date, excluded.watched_date),
                source = 'app',
                updated_at = datetime('now')""",
        (tmdb_id, rating, watched_date, watched_date),
    )
    # Watched films leave the watchlist.
    conn.execute("DELETE FROM feedback WHERE tmdb_id=? AND kind='want_to_watch'", (tmdb_id,))
    conn.commit()


def clear_rating(conn: sqlite3.Connection, tmdb_id: int) -> None:
    conn.execute("UPDATE ratings SET rating=NULL, source='app', updated_at=datetime('now') WHERE tmdb_id=?", (tmdb_id,))
    conn.commit()


def set_watched_date(conn: sqlite3.Connection, tmdb_id: int, watched_date: str) -> None:
    conn.execute("UPDATE ratings SET watched_date=?, updated_at=datetime('now') WHERE tmdb_id=?", (watched_date, tmdb_id))
    conn.commit()


def unwatch(conn: sqlite3.Connection, tmdb_id: int) -> None:
    """Remove from your films entirely (it becomes recommendable again)."""
    conn.execute("DELETE FROM ratings WHERE tmdb_id=?", (tmdb_id,))
    conn.execute("DELETE FROM feedback WHERE tmdb_id=? AND kind='seen'", (tmdb_id,))
    conn.commit()


def set_watchlist(conn: sqlite3.Connection, tmdb_id: int, on: bool) -> None:
    conn.execute("DELETE FROM feedback WHERE tmdb_id=? AND kind='want_to_watch'", (tmdb_id,))
    if on:
        conn.execute("INSERT INTO feedback(tmdb_id, kind) VALUES (?, 'want_to_watch')", (tmdb_id,))
    conn.commit()


def set_not_interested(conn: sqlite3.Connection, tmdb_id: int, on: bool) -> None:
    conn.execute("DELETE FROM feedback WHERE tmdb_id=? AND kind='not_interested'", (tmdb_id,))
    if on:
        conn.execute("INSERT INTO feedback(tmdb_id, kind) VALUES (?, 'not_interested')", (tmdb_id,))
    conn.commit()


SORTS = {
    "recent": "COALESCE(r.watched_date, '') DESC, r.updated_at DESC",
    "rating": "r.rating IS NULL, r.rating DESC, COALESCE(r.watched_date, '') DESC",
    "title": "m.title COLLATE NOCASE",
    "year": "m.year DESC",
}


def my_films(conn: sqlite3.Connection, sort: str = "recent", min_rating: float | None = None) -> list[dict]:
    from .db import movie_row_to_dict

    order = SORTS.get(sort, SORTS["recent"])
    where, params = "", []
    if min_rating is not None:
        where, params = "WHERE r.rating >= ?", [min_rating]
    rows = conn.execute(
        f"""SELECT m.*, r.rating AS my_rating, r.watched_date AS my_watched_date FROM ratings r
            JOIN movies m USING (tmdb_id) {where} ORDER BY {order}""",
        params,
    ).fetchall()
    return [movie_row_to_dict(r) for r in rows]


def watchlist(conn: sqlite3.Connection) -> list[dict]:
    from .db import movie_row_to_dict

    rows = conn.execute(
        """SELECT m.* FROM movies m
           JOIN (SELECT tmdb_id, MAX(created_at) AS at FROM feedback WHERE kind='want_to_watch' GROUP BY tmdb_id) f
             ON f.tmdb_id = m.tmdb_id
           WHERE m.tmdb_id NOT IN (SELECT tmdb_id FROM ratings)
           ORDER BY f.at DESC"""
    ).fetchall()
    return [movie_row_to_dict(r) for r in rows]
