"""One-off backfill from a Letterboxd data export (ratings.csv + watched.csv)."""

from __future__ import annotations

import csv
import logging
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .tmdb import TMDB, TMDBError

log = logging.getLogger(__name__)


@dataclass
class LetterboxdFilm:
    name: str
    year: int | None
    uri: str
    rating: float | None
    date: str | None  # date logged/rated, YYYY-MM-DD


def _int(s: str | None) -> int | None:
    try:
        return int(s) if s else None
    except ValueError:
        return None


def _float(s: str | None) -> float | None:
    try:
        return float(s) if s else None
    except ValueError:
        return None


def read_export(ratings_csv: Path | None, watched_csv: Path | None) -> list[LetterboxdFilm]:
    """Merge watched.csv and ratings.csv by Letterboxd URI (ratings win)."""
    films: dict[str, LetterboxdFilm] = {}
    for path, has_rating in ((watched_csv, False), (ratings_csv, True)):
        if not path:
            continue
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                uri = (row.get("Letterboxd URI") or "").strip()
                name = (row.get("Name") or "").strip()
                if not uri or not name:
                    continue
                film = LetterboxdFilm(
                    name=name,
                    year=_int(row.get("Year")),
                    uri=uri,
                    rating=_float(row.get("Rating")) if has_rating else None,
                    date=(row.get("Date") or "").strip() or None,
                )
                prev = films.get(uri)
                if prev and film.rating is None:
                    film.rating = prev.rating
                films[uri] = film
    return list(films.values())


def normalize_title(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"^(the|a|an) ", "", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def _result_year(r: dict) -> int | None:
    return _int((r.get("release_date") or "")[:4])


def choose_match(name: str, year: int | None, results: list[dict]) -> tuple[dict | None, str]:
    """Pick the TMDB result matching a Letterboxd (title, year). Returns (result, method|reason)."""
    if not results:
        return None, "no search results"
    target = normalize_title(name)

    def title_ok(r: dict) -> bool:
        return target in {normalize_title(r.get("title") or ""), normalize_title(r.get("original_title") or "")}

    def year_diff(r: dict) -> int:
        ry = _result_year(r)
        return abs(ry - year) if (ry and year) else (0 if not year else 99)

    exact = [r for r in results if title_ok(r) and year_diff(r) <= 1]
    if exact:
        # Prefer the exact year, then the better-known film.
        return min(exact, key=lambda r: (year_diff(r), -(r.get("vote_count") or 0))), "exact"
    same_year = [r for r in results if year and year_diff(r) == 0]
    if len(same_year) == 1:
        # Letterboxd and TMDB sometimes use different (e.g. translated) titles.
        return same_year[0], "fuzzy"
    return None, f"ambiguous: {len(results)} results, none with matching title+year"


def match_film(tmdb: TMDB, film: LetterboxdFilm) -> tuple[dict | None, str]:
    searches = []
    if film.year:
        searches += [{"primary_release_year": film.year}, {"year": film.year}]
    searches.append({})
    last_reason = "no search results"
    for kwargs in searches:
        results = tmdb.search_movie(film.name, **kwargs)
        match, method = choose_match(film.name, film.year, results)
        if match:
            return match, method
        last_reason = method
    return None, last_reason


def upsert_rating(conn: sqlite3.Connection, tmdb_id: int, rating: float | None, date: str | None) -> None:
    """CSV backfill: never overwrite data that came from RSS or the app."""
    conn.execute(
        """
        INSERT INTO ratings(tmdb_id, rating, watched_date, source) VALUES (?, ?, ?, 'csv')
        ON CONFLICT(tmdb_id) DO UPDATE SET
            rating = COALESCE(excluded.rating, ratings.rating),
            watched_date = COALESCE(ratings.watched_date, excluded.watched_date),
            updated_at = datetime('now')
        WHERE ratings.source = 'csv'
        """,
        (tmdb_id, rating, date),
    )


def import_export(
    conn: sqlite3.Connection,
    tmdb: TMDB,
    ratings_csv: Path | None,
    watched_csv: Path | None,
    unmatched_report: Path | None = None,
) -> dict[str, int]:
    from .enrich import upsert_basic

    films = read_export(ratings_csv, watched_csv)
    genre_names = tmdb.genres()
    stats = {"total": len(films), "cached": 0, "exact": 0, "fuzzy": 0, "unmatched": 0}
    for i, film in enumerate(films, 1):
        row = conn.execute("SELECT tmdb_id FROM letterboxd_map WHERE letterboxd_uri=?", (film.uri,)).fetchone()
        if row:
            tmdb_id = row[0]
            stats["cached"] += 1
        else:
            try:
                match, method = match_film(tmdb, film)
            except TMDBError as e:
                match, method = None, f"TMDB error: {e}"
            if not match:
                conn.execute(
                    "INSERT OR REPLACE INTO unmatched(letterboxd_uri, name, year, rating, reason) VALUES (?,?,?,?,?)",
                    (film.uri, film.name, film.year, film.rating, method),
                )
                stats["unmatched"] += 1
                continue
            tmdb_id = match["id"]
            upsert_basic(conn, match, genre_names)
            conn.execute(
                "INSERT OR REPLACE INTO letterboxd_map(letterboxd_uri, tmdb_id, method) VALUES (?,?,?)",
                (film.uri, tmdb_id, method),
            )
            conn.execute("DELETE FROM unmatched WHERE letterboxd_uri=?", (film.uri,))
            stats[method] += 1
        upsert_rating(conn, tmdb_id, film.rating, film.date)
        if i % 100 == 0:
            conn.commit()
            log.info("imported %d/%d", i, len(films))
    conn.commit()
    if unmatched_report:
        write_unmatched_report(conn, unmatched_report)
    return stats


def write_unmatched_report(conn: sqlite3.Connection, path: Path) -> int:
    rows = conn.execute("SELECT letterboxd_uri, name, year, rating, reason FROM unmatched ORDER BY name").fetchall()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["letterboxd_uri", "name", "year", "rating", "reason"])
        w.writerows([tuple(r) for r in rows])
    return len(rows)


def manual_match(conn: sqlite3.Connection, tmdb: TMDB, letterboxd_uri: str, tmdb_id: int) -> None:
    """Resolve an unmatched row, or fix a wrong automatic match: `snob match <uri> <tmdb_id>`."""
    from .enrich import upsert_details

    row = conn.execute("SELECT rating FROM unmatched WHERE letterboxd_uri=?", (letterboxd_uri,)).fetchone()
    upsert_details(conn, tmdb.movie(tmdb_id))
    old = conn.execute("SELECT tmdb_id FROM letterboxd_map WHERE letterboxd_uri=?", (letterboxd_uri,)).fetchone()
    if old and old[0] != tmdb_id:
        conn.execute(
            "UPDATE OR REPLACE ratings SET tmdb_id=? WHERE tmdb_id=? AND source='csv'", (tmdb_id, old[0])
        )
    conn.execute(
        "INSERT OR REPLACE INTO letterboxd_map(letterboxd_uri, tmdb_id, method) VALUES (?,?, 'manual')",
        (letterboxd_uri, tmdb_id),
    )
    if row:
        upsert_rating(conn, tmdb_id, row["rating"], None)
        conn.execute("DELETE FROM unmatched WHERE letterboxd_uri=?", (letterboxd_uri,))
    conn.commit()
