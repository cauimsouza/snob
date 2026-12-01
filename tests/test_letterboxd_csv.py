from snob.letterboxd_csv import choose_match, import_export, manual_match, normalize_title, read_export

from .conftest import FakeTMDB

RATINGS = """Date,Name,Year,Letterboxd URI,Rating
2024-01-02,Heat,1995,https://boxd.it/aaa,5
2024-02-03,Amélie,2001,https://boxd.it/bbb,4.5
2024-03-04,Nonexistent Film,1999,https://boxd.it/ccc,2
"""
WATCHED = """Date,Name,Year,Letterboxd URI
2023-12-01,Heat,1995,https://boxd.it/aaa
2023-12-02,Stalker,1979,https://boxd.it/ddd
"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_read_export_merges_and_ratings_win(tmp_path):
    films = {f.uri: f for f in read_export(write(tmp_path, "r.csv", RATINGS), write(tmp_path, "w.csv", WATCHED))}
    assert len(films) == 4
    assert films["https://boxd.it/aaa"].rating == 5.0
    assert films["https://boxd.it/ddd"].rating is None  # watched but unrated
    assert films["https://boxd.it/bbb"].name == "Amélie"
    assert films["https://boxd.it/bbb"].year == 2001


def test_read_export_handles_bom(tmp_path):
    p = tmp_path / "r.csv"
    p.write_bytes("﻿".encode() + RATINGS.encode())
    assert len(read_export(p, None)) == 3


def test_normalize_title():
    assert normalize_title("Amélie") == "amelie"
    assert normalize_title("The Good, the Bad & the Ugly") == "good the bad and the ugly"
    assert normalize_title("Se7en") == "se7en"


def r(id, title, date, votes=100, original=None):
    return {"id": id, "title": title, "original_title": original or title, "release_date": date, "vote_count": votes}


def test_choose_match_prefers_exact_title_and_year():
    results = [r(1, "Heat", "1986-01-01", 50), r(2, "Heat", "1995-12-15", 9000), r(3, "Heat Wave", "1995-01-01")]
    match, method = choose_match("Heat", 1995, results)
    assert (match["id"], method) == (2, "exact")


def test_choose_match_tolerates_one_year_off():
    match, method = choose_match("Heat", 1996, [r(2, "Heat", "1995-12-15")])
    assert match["id"] == 2 and method == "exact"


def test_choose_match_original_title():
    match, _ = choose_match("Le Fabuleux Destin d'Amélie Poulain", 2001,
                            [r(194, "Amélie", "2001-04-25", original="Le Fabuleux Destin d'Amélie Poulain")])
    assert match["id"] == 194


def test_choose_match_single_same_year_is_fuzzy():
    match, method = choose_match("Spirited Away", 2001, [r(129, "Sen to Chihiro no Kamikakushi", "2001-07-20")])
    assert match["id"] == 129 and method == "fuzzy"


def test_choose_match_ambiguous_is_unmatched():
    match, reason = choose_match("X", 2000, [r(1, "Y", "2000-01-01"), r(2, "Z", "2000-05-01")])
    assert match is None and "ambiguous" in reason


def test_import_end_to_end(conn, tmp_path):
    tmdb = FakeTMDB(search={
        ("Heat", (("primary_release_year", 1995),)): [r(949, "Heat", "1995-12-15")],
        ("Amélie", (("primary_release_year", 2001),)): [r(194, "Amélie", "2001-04-25")],
        ("Stalker", (("primary_release_year", 1979),)): [r(1398, "Stalker", "1979-05-25")],
    })
    report = tmp_path / "unmatched.csv"
    stats = import_export(conn, tmdb, write(tmp_path, "r.csv", RATINGS), write(tmp_path, "w.csv", WATCHED), report)
    assert stats == {"total": 4, "cached": 0, "exact": 3, "fuzzy": 0, "unmatched": 1}
    ratings = {row[0]: row[1] for row in conn.execute("SELECT tmdb_id, rating FROM ratings")}
    assert ratings == {949: 5.0, 194: 4.5, 1398: None}
    assert "Nonexistent Film" in report.read_text()
    # The unmatched film was searched with year, year-any, then without year.
    assert [c for c in tmdb.search_calls if c[0] == "Nonexistent Film"] == [
        ("Nonexistent Film", {"primary_release_year": 1999}),
        ("Nonexistent Film", {"year": 1999}),
        ("Nonexistent Film", {}),
    ]

    # Re-import: matched films come from letterboxd_map, no new searches for them.
    tmdb.search_calls.clear()
    stats = import_export(conn, tmdb, write(tmp_path, "r.csv", RATINGS), write(tmp_path, "w.csv", WATCHED))
    assert stats["cached"] == 3
    assert {c[0] for c in tmdb.search_calls} == {"Nonexistent Film"}


def test_csv_import_does_not_clobber_rss(conn, tmp_path):
    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (949, 3.5, 'rss')")
    tmdb = FakeTMDB(search={"Heat": [r(949, "Heat", "1995-12-15")]})
    import_export(conn, tmdb, write(tmp_path, "r.csv", "Date,Name,Year,Letterboxd URI,Rating\n2024-01-01,Heat,1995,u1,5\n"), None)
    assert conn.execute("SELECT rating, source FROM ratings WHERE tmdb_id=949").fetchone()[:] == (3.5, "rss")


def test_manual_match_resolves_unmatched(conn, tmp_path):
    import_export(conn, FakeTMDB(), write(tmp_path, "r.csv", RATINGS), None)
    assert conn.execute("SELECT COUNT(*) FROM unmatched").fetchone()[0] == 3
    details = {"id": 555, "title": "Real Title", "release_date": "1999-01-01", "overview": "x",
               "genres": [], "credits": {"cast": [], "crew": []}, "keywords": {"keywords": []}}
    manual_match(conn, FakeTMDB(details={555: details}), "https://boxd.it/ccc", 555)
    assert conn.execute("SELECT rating FROM ratings WHERE tmdb_id=555").fetchone()[0] == 2.0
    assert conn.execute("SELECT COUNT(*) FROM unmatched").fetchone()[0] == 2
