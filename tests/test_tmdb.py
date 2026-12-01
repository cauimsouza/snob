import httpx
import pytest

from snob import tmdb as tmdb_mod
from snob.enrich import enrich, parse_details
from snob.tmdb import TMDB, TMDBError


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(tmdb_mod.time, "sleep", lambda s: None)


def make(conn, handler):
    client = httpx.Client(base_url="https://api.themoviedb.org/3", transport=httpx.MockTransport(handler))
    return TMDB(conn, api_key="k", client=client, min_interval=0)


def test_retries_429_then_caches(conn):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"results": [{"id": 1, "title": "X"}]})

    t = make(conn, handler)
    assert t.search_movie("X", primary_release_year=2000) == [{"id": 1, "title": "X"}]
    assert len(calls) == 2
    assert calls[1].url.params["api_key"] == "k"
    assert calls[1].url.params["primary_release_year"] == "2000"
    assert "year" not in calls[1].url.params  # None params are dropped
    # Second identical call is served from the SQLite cache.
    assert t.search_movie("X", primary_release_year=2000)[0]["id"] == 1
    assert len(calls) == 2


def test_404_raises(conn):
    t = make(conn, lambda r: httpx.Response(404, json={}))
    with pytest.raises(TMDBError):
        t.movie(1)


def test_gives_up_after_retries(conn):
    t = make(conn, lambda r: httpx.Response(503))
    with pytest.raises(TMDBError):
        t.popular(1)


DETAILS = {
    "id": 949, "title": "Heat", "original_title": "Heat", "release_date": "1995-12-15", "overview": "Cops and robbers.",
    "genres": [{"id": 80, "name": "Crime"}, {"id": 18, "name": "Drama"}], "runtime": 170,
    "vote_average": 7.9, "vote_count": 7000, "popularity": 40.0, "poster_path": "/p.jpg",
    "credits": {
        "cast": [{"name": "Robert De Niro", "order": 1}, {"name": "Al Pacino", "order": 0}],
        "crew": [{"name": "Michael Mann", "job": "Director"}, {"name": "Michael Mann", "job": "Writer"}],
    },
    "keywords": {"keywords": [{"name": "heist"}, {"name": "los angeles"}]},
}


def test_parse_details():
    m = parse_details(DETAILS)
    assert m["year"] == 1995
    assert m["director"] == "Michael Mann"
    assert m["cast"] == '["Al Pacino", "Robert De Niro"]'
    assert m["keywords"] == '["heist", "los angeles"]'


def test_enrich_fills_rated_films_and_resets_vector(conn):
    import sqlite_vec

    conn.execute("INSERT INTO movies(tmdb_id, title, detailed) VALUES (949, 'Heat', 0)")
    conn.execute("INSERT INTO movie_vectors(tmdb_id, embedding) VALUES (949, ?)", (sqlite_vec.serialize_float32([0.1] * 384),))
    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (949, 5, 'rss')")
    t = make(conn, lambda r: httpx.Response(200, json=DETAILS))
    assert enrich(conn, t) == 1
    row = conn.execute("SELECT director, detailed, runtime FROM movies WHERE tmdb_id=949").fetchone()
    assert tuple(row) == ("Michael Mann", 1, 170)
    assert conn.execute("SELECT COUNT(*) FROM movie_vectors").fetchone()[0] == 0  # will be re-embedded
    assert enrich(conn, t) == 0  # fresh now


def test_refresh_policy_by_film_age(conn):
    from datetime import date

    from snob.enrich import films_to_enrich

    def film(tmdb_id, year, days_ago, detailed=1, countries="[]"):
        conn.execute(
            """INSERT INTO movies(tmdb_id, title, year, detailed, countries, updated_at)
               VALUES (?, 'x', ?, ?, ?, datetime('now', ?))""",
            (tmdb_id, year, detailed, countries, f"-{days_ago} days"),
        )
        conn.execute("INSERT INTO candidates(tmdb_id, source) VALUES (?, 'top_rated')", (tmdb_id,))

    film(1, 1962, 200)               # old film, refreshed 200 days ago: not due (yearly)
    film(2, 1962, 400)               # old film, 400 days ago: due
    film(3, 2025, 40)                # recent film, 40 days ago: due (monthly)
    film(4, 2025, 10)                # recent film, 10 days ago: not due
    film(5, None, 40)                # unknown/upcoming release: treated as recent, due
    film(6, 1962, 1, detailed=0)     # never detailed: always fetched
    film(7, 1962, 1, countries=None)  # missing countries: always fetched
    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (8, 5, 'app')")  # not in movies at all
    today = date(2026, 12, 1)
    assert set(films_to_enrich(conn, today=today)) == {2, 3, 5, 6, 7, 8}
    # The refresh cap never holds back films that have no details yet.
    assert set(films_to_enrich(conn, today=today, max_refresh=1)) == {6, 7, 8, 2}
