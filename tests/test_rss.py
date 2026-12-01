from snob.db import data_version
from snob.rss import parse_feed, upsert_entries

FEED = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0" xmlns:letterboxd="https://letterboxd.com" xmlns:tmdb="https://themoviedb.org"
     xmlns:dc="http://purl.org/dc/elements/1.1/">
<channel>
  <title>Letterboxd - someone</title>
  <item>
    <title>Heat, 1995 - ★★★★★</title>
    <link>https://letterboxd.com/someone/film/heat/</link>
    <guid isPermaLink="false">letterboxd-review-2</guid>
    <letterboxd:watchedDate>2026-11-20</letterboxd:watchedDate>
    <letterboxd:rewatch>Yes</letterboxd:rewatch>
    <letterboxd:filmTitle>Heat</letterboxd:filmTitle>
    <letterboxd:filmYear>1995</letterboxd:filmYear>
    <letterboxd:memberRating>5.0</letterboxd:memberRating>
    <tmdb:movieId>949</tmdb:movieId>
  </item>
  <item>
    <title>Stalker, 1979</title>
    <guid isPermaLink="false">letterboxd-watch-3</guid>
    <letterboxd:watchedDate>2026-11-18</letterboxd:watchedDate>
    <letterboxd:filmTitle>Stalker</letterboxd:filmTitle>
    <letterboxd:filmYear>1979</letterboxd:filmYear>
    <tmdb:movieId>1398</tmdb:movieId>
  </item>
  <item>
    <title>Heat, 1995 - ★★★★</title>
    <guid isPermaLink="false">letterboxd-review-1</guid>
    <letterboxd:watchedDate>2026-10-01</letterboxd:watchedDate>
    <letterboxd:filmTitle>Heat</letterboxd:filmTitle>
    <letterboxd:filmYear>1995</letterboxd:filmYear>
    <letterboxd:memberRating>4.0</letterboxd:memberRating>
    <tmdb:movieId>949</tmdb:movieId>
  </item>
  <item>
    <title>My favourite list</title>
    <guid isPermaLink="false">letterboxd-list-77</guid>
  </item>
</channel>
</rss>"""


def test_parse_feed_skips_lists_and_sorts_oldest_first():
    entries = parse_feed(FEED)
    assert [e.guid for e in entries] == ["letterboxd-review-1", "letterboxd-watch-3", "letterboxd-review-2"]
    assert entries[0].tmdb_id == 949 and entries[0].rating == 4.0 and entries[0].year == 1995
    assert entries[1].rating is None


def test_upsert_is_idempotent_and_latest_entry_wins(conn):
    entries = parse_feed(FEED)
    assert upsert_entries(conn, entries) == 3
    rows = {r["tmdb_id"]: r for r in conn.execute("SELECT * FROM ratings")}
    assert rows[949]["rating"] == 5.0  # rewatch re-rated it
    assert rows[949]["watched_date"] == "2026-11-20"
    assert rows[949]["letterboxd_guid"] == "letterboxd-review-2"
    assert rows[1398]["rating"] is None
    assert conn.execute("SELECT title FROM movies WHERE tmdb_id=1398").fetchone()[0] == "Stalker"

    version = data_version(conn)
    assert upsert_entries(conn, entries) == 0
    assert upsert_entries(conn, parse_feed(FEED)) == 0
    assert data_version(conn) == version  # nothing changed, recommendations stay fresh
    assert conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0] == 2


def test_unrated_rewatch_keeps_rating(conn):
    upsert_entries(conn, parse_feed(FEED))
    later = FEED.replace("letterboxd-watch-3", "letterboxd-watch-9").replace("2026-11-18", "2026-11-25")
    later = later.replace("<tmdb:movieId>1398</tmdb:movieId>", "<tmdb:movieId>949</tmdb:movieId>")
    assert upsert_entries(conn, parse_feed(later)) == 1
    row = conn.execute("SELECT rating, watched_date FROM ratings WHERE tmdb_id=949").fetchone()
    assert tuple(row) == (5.0, "2026-11-25")


def test_rss_overrides_csv(conn):
    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (949, 3.0, 'csv')")
    upsert_entries(conn, parse_feed(FEED))
    assert tuple(conn.execute("SELECT rating, source FROM ratings WHERE tmdb_id=949").fetchone()) == (5.0, "rss")
