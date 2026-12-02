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

    film(1, 1962, 1000)              # old film, refreshed 1000 days ago: not due (every 3 years)
    film(2, 1962, 1100)              # old film, 1100 days ago: due
    film(3, 2025, 100)               # recent film, 100 days ago: due (every 90 days)
    film(4, 2025, 80)                # recent film, 80 days ago: not due
    film(5, None, 100)               # unknown/upcoming release: treated as recent, due
    film(6, 1962, 1, detailed=0)     # never detailed: always fetched
    film(7, 1962, 1, countries=None)  # missing countries: always fetched
    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (8, 5, 'app')")  # not in movies at all
    today = date(2026, 12, 1)
    assert set(films_to_enrich(conn, today=today)) == {2, 3, 5, 6, 7, 8}
    # The refresh cap never holds back films that have no details yet.
    assert set(films_to_enrich(conn, today=today, max_refresh=1)) == {6, 7, 8, 2}


def test_cache_expiry_is_jittered_but_never_longer_than_ttl(conn, monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"results": [], "total_pages": 1})

    t = make(conn, handler)
    now = 1_000_000.0
    monkeypatch.setattr(tmdb_mod.time, "time", lambda: now)
    t.popular(1)
    fetched_at, expires_at = conn.execute("SELECT fetched_at, expires_at FROM tmdb_cache").fetchone()
    ttl = 6 * tmdb_mod.DAY
    assert fetched_at + 0.8 * ttl <= expires_at <= fetched_at + ttl

    now = expires_at - 1
    t.popular(1)
    assert len(calls) == 1  # still cached
    now = expires_at + 1
    t.popular(1)
    assert len(calls) == 2  # expired at its jittered time, before the full ttl


def test_shorter_ttl_in_code_caps_stored_expiry(conn):
    conn.execute(
        "INSERT INTO tmdb_cache(key, payload, fetched_at, expires_at) VALUES (?, '{}', ?, ?)",
        ("/x?", 0.0, 1e12),
    )
    calls = []
    t = make(conn, lambda r: calls.append(r) or httpx.Response(200, json={"fresh": True}))
    assert t.get("/x", ttl=10) == {"fresh": True}
    assert len(calls) == 1


def test_pool_prunes_unseen_candidates_and_keeps_favourites_recs(conn):
    from snob.enrich import build_candidate_pool, new_favourites

    def handler(request):
        path = request.url.path
        if path.endswith("/genre/movie/list"):
            return httpx.Response(200, json={"genres": []})
        if path.endswith("/movie/top_rated"):
            return httpx.Response(200, json={"results": [{"id": 10, "title": "Top"}], "total_pages": 1})
        if path.endswith("/movie/popular"):
            return httpx.Response(200, json={"results": [{"id": 20, "title": "Pop"}], "total_pages": 1})
        if path.endswith("/949/recommendations"):
            return httpx.Response(200, json={"results": [{"id": 30, "title": "Rec"}], "total_pages": 1})
        return httpx.Response(404, json={})

    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (949, 5, 'app')")
    assert new_favourites(conn) == [949]
    # Popular once, long ago, and not in any list since.
    conn.execute("INSERT INTO movies(tmdb_id, title) VALUES (99, 'Old hit')")
    conn.execute("INSERT INTO candidates(tmdb_id, source, last_seen) VALUES (99, 'popular', datetime('now', '-61 days'))")
    # Seen in the top-rated list 61 days ago, and again in this run.
    conn.execute("INSERT INTO candidates(tmdb_id, source, last_seen) VALUES (10, 'top_rated', datetime('now', '-61 days'))")

    counts = build_candidate_pool(conn, make(conn, handler))
    assert counts == {"top_rated": 0, "popular": 1, "tmdb_rec": 1, "pruned": 1}
    pool = {tuple(r) for r in conn.execute("SELECT tmdb_id, source, seed_id FROM candidates")}
    assert pool == {(10, "top_rated", 0), (20, "popular", 0), (30, "tmdb_rec", 949)}
    assert new_favourites(conn) == []


def test_nightly_fetches_recs_only_for_new_favourites(conn):
    from snob.enrich import add_recommendations, new_favourites

    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith("/genre/movie/list"):
            return httpx.Response(200, json={"genres": []})
        return httpx.Response(200, json={"results": [{"id": 30, "title": "Rec"}], "total_pages": 1})

    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (1, 5, 'app'), (2, 4, 'app'), (3, 3, 'app')")
    conn.execute("INSERT INTO candidates(tmdb_id, source, seed_id) VALUES (40, 'tmdb_rec', 1)")
    assert new_favourites(conn) == [2]
    assert add_recommendations(conn, make(conn, handler), new_favourites(conn)) == 1
    assert [p for p in seen if "recommendations" in p] == ["/3/movie/2/recommendations"]
