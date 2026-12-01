import csv

import pytest
from fastapi.testclient import TestClient

from snob import library
from snob.cli import main
from snob.config import Settings
from snob.db import connect, data_version

from .conftest import FakeTMDB, add_movie

DETAILS = {
    "id": 777, "title": "Wild Strawberries", "original_title": "Smultronstället", "release_date": "1957-12-26",
    "overview": "An elderly professor travels to receive an honorary degree.", "runtime": 91,
    "genres": [{"id": 18, "name": "Drama"}], "vote_average": 8.2, "vote_count": 2000, "poster_path": "/ws.jpg",
    "credits": {"cast": [{"name": "Victor Sjöström", "order": 0}], "crew": [{"name": "Ingmar Bergman", "job": "Director"}]},
    "keywords": {"keywords": [{"name": "old age"}]},
    "production_countries": [{"iso_3166_1": "SE", "name": "Sweden"}],
}


def test_watch_rate_and_watchlist_lifecycle(conn):
    add_movie(conn, 1, "Film")
    library.set_watchlist(conn, 1, True)
    assert library.status(conn, 1).on_watchlist
    assert [m["tmdb_id"] for m in library.watchlist(conn)] == [1]

    library.set_watched(conn, 1, None, keep_rating=True)
    s = library.status(conn, 1)
    assert s.watched and s.rating is None and s.watched_date and not s.on_watchlist
    assert library.watchlist(conn) == []

    library.set_watched(conn, 1, 4.5)
    assert library.status(conn, 1).rating == 4.5
    library.set_watched(conn, 1, None, keep_rating=True)  # "Watched" again keeps the stars
    assert library.status(conn, 1).rating == 4.5

    library.set_watched_date(conn, 1, "2025-01-02")
    library.clear_rating(conn, 1)
    s = library.status(conn, 1)
    assert (s.rating, s.watched_date) == (None, "2025-01-02")

    library.unwatch(conn, 1)
    assert not library.status(conn, 1).watched


def test_app_rating_overrides_letterboxd_import(conn):
    add_movie(conn, 1, "Film")
    conn.execute("INSERT INTO ratings(tmdb_id, rating, watched_date, source) VALUES (1, 3.0, '2023-01-01', 'csv')")
    v = data_version(conn)
    library.set_watched(conn, 1, 4.0)
    row = conn.execute("SELECT rating, watched_date, source FROM ratings WHERE tmdb_id=1").fetchone()
    assert tuple(row) == (4.0, "2023-01-01", "app")  # keeps the original watched date
    assert data_version(conn) > v  # recommendations go stale


def test_rejects_bad_rating(conn):
    with pytest.raises(ValueError):
        library.set_watched(conn, 1, 4.2)


def test_my_films_sorting(conn):
    for i, (title, r, d) in enumerate([("B", 3.0, "2024-01-01"), ("A", 5.0, "2023-01-01"), ("C", None, "2025-01-01")], 1):
        add_movie(conn, i, title)
        conn.execute("INSERT INTO ratings(tmdb_id, rating, watched_date, source) VALUES (?, ?, ?, 'app')", (i, r, d))
    assert [m["title"] for m in library.my_films(conn, "recent")] == ["C", "B", "A"]
    assert [m["title"] for m in library.my_films(conn, "rating")] == ["A", "B", "C"]
    assert [m["title"] for m in library.my_films(conn, "title")] == ["A", "B", "C"]
    assert [m["title"] for m in library.my_films(conn, "bogus")] == ["C", "B", "A"]


@pytest.fixture
def client(tmp_path):
    settings = Settings(db_path=tmp_path / "lib.db", tmdb_api_key="x", llm_provider="none")
    tmdb = FakeTMDB(
        search={"wild strawberries": [{"id": 777, "title": "Wild Strawberries", "original_title": "Smultronstället",
                                       "release_date": "1957-12-26", "poster_path": "/ws.jpg"}]},
        details={777: DETAILS},
    )
    app = create_app_with(settings, tmdb)
    return TestClient(app), settings


def create_app_with(settings, tmdb):
    from snob.web import create_app

    return create_app(settings, tmdb_factory=lambda conn: tmdb)


def test_search_film_page_and_diary_actions(client):
    c, settings = client
    page = c.get("/search", params={"q": "wild strawberries"})
    assert page.status_code == 200 and "Wild Strawberries" in page.text and "<html" in page.text
    partial = c.get("/search", params={"q": "wild strawberries"}, headers={"HX-Request": "true"})
    assert "<html" not in partial.text and "/film/777" in partial.text
    assert 'hx-get="/film/777/meta"' in partial.text  # director/country load lazily
    assert "<ol" not in partial.text  # no numbering
    meta = c.get("/film/777/meta")
    assert "Ingmar Bergman · Sweden · Drama · 91 min" in meta.text
    # Once known, search renders the details directly.
    partial = c.get("/search", params={"q": "wild strawberries"}, headers={"HX-Request": "true"})
    assert "Ingmar Bergman · Sweden" in partial.text and "/meta" not in partial.text
    assert "No films found" in c.get("/search", params={"q": "zzz"}).text

    film = c.get("/film/777")
    assert film.status_code == 200 and "Ingmar Bergman · Sweden" in film.text and "Want to watch" in film.text

    box = c.post("/film/777/watchlist-add")
    assert "✓ On watchlist" in box.text
    assert "Wild Strawberries" in c.get("/watchlist").text

    box = c.post("/film/777/rate", data={"rating": "4.5"})
    assert box.status_code == 200 and "Watched" in box.text and box.text.count("star left on") + box.text.count("star right on") == 9
    assert box.text.count('class="star ') == 10  # 5 stars, each split in two halves
    assert 'data-current="4½"' in box.text
    assert "Wild Strawberries" not in c.get("/watchlist").text

    films = c.get("/films", params={"sort": "rating"})
    assert "Wild Strawberries" in films.text and "average" not in films.text and "<ol" not in films.text

    box = c.post("/film/777/date", data={"watched_date": "2024-05-06"})
    assert box.status_code == 200 and "Watched 6 May 2024" in box.text
    assert c.post("/film/777/date", data={"watched_date": "nope"}).status_code == 400
    assert c.post("/film/777/rate", data={"rating": "6"}).status_code == 400
    assert c.post("/film/777/explode").status_code == 404
    assert c.get("/film/424242").status_code == 404

    box = c.post("/film/777/unwatch?compact=1")
    assert "Watched</button>" in box.text and "compact" in box.text
    assert "not endorsed or certified by TMDB" in c.get("/about").text
    conn = connect(settings.db_path)
    assert conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0] == 0


def test_export_and_backup(tmp_path, monkeypatch, capsys):
    db = tmp_path / "x.db"
    conn = connect(db)
    add_movie(conn, 1, "Persona", year=1966)
    add_movie(conn, 2, "Stalker", year=1979)
    library.set_watched(conn, 1, 4.0, watched_date="2024-02-03")
    library.set_watchlist(conn, 2, True)
    conn.close()
    monkeypatch.setenv("SNOB_DB", str(db))
    monkeypatch.chdir(tmp_path)

    main(["export", "films.csv"])
    main(["export", "--watchlist", "wl.csv"])
    rows = list(csv.DictReader(open(tmp_path / "films.csv")))
    assert rows == [{"tmdbID": "1", "Title": "Persona", "Year": "1966", "Rating": "4.0", "WatchedDate": "2024-02-03"}]
    assert list(csv.DictReader(open(tmp_path / "wl.csv"))) == [{"tmdbID": "2", "Title": "Stalker", "Year": "1979"}]

    for _ in range(3):
        main(["backup", "--dir", "bk", "--keep", "2"])
        import time; time.sleep(1.05)
    backups = sorted((tmp_path / "bk").glob("snob-*.db"))
    assert len(backups) == 2
    assert connect(backups[-1]).execute("SELECT rating FROM ratings WHERE tmdb_id=1").fetchone()[0] == 4.0


def test_export_and_import_diary(tmp_path, monkeypatch, capsys):
    import snob.cli as cli

    src = tmp_path / "src.db"
    conn = connect(src)
    add_movie(conn, 1, "Persona", year=1966)
    add_movie(conn, 2, "Stalker", year=1979)
    library.set_watched(conn, 1, 4.5, watched_date="2024-02-03")
    library.set_watchlist(conn, 2, True)
    conn.close()
    monkeypatch.setenv("SNOB_DB", str(src))
    main(["export-diary"])
    out = capsys.readouterr().out
    block = out.split("<<'EOF'\n")[1].split("\nEOF")[0]
    (tmp_path / "diary.txt").write_text(block)

    monkeypatch.setenv("SNOB_DB", str(tmp_path / "dest.db"))
    monkeypatch.setattr(cli, "_tmdb", lambda conn, settings: FakeTMDB(details={1: {**DETAILS, "id": 1}, 2: {**DETAILS, "id": 2}}))
    main(["import-diary", str(tmp_path / "diary.txt")])
    dest = connect(tmp_path / "dest.db")
    assert tuple(dest.execute("SELECT rating, watched_date, source FROM ratings WHERE tmdb_id=1").fetchone()) == (4.5, "2024-02-03", "app")
    assert library.status(dest, 2).on_watchlist
    main(["import-diary", str(tmp_path / "diary.txt")])  # idempotent
    assert dest.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1

    (tmp_path / "bad.txt").write_text("not a diary")
    with pytest.raises(SystemExit):
        main(["import-diary", str(tmp_path / "bad.txt")])
