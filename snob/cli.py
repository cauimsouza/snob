"""Command line: `snob <command>`. Run `snob -h` for the list."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

from .config import Settings, get_settings
from .db import connect

log = logging.getLogger("snob")


def _tmdb(conn: sqlite3.Connection, settings: Settings):
    if not settings.has_tmdb:
        sys.exit("TMDB_API_KEY (or TMDB_READ_TOKEN) is not set.")
    from .tmdb import make_tmdb

    return make_tmdb(conn, settings)


def cmd_import_csv(conn, settings, args):
    from .letterboxd_csv import import_export

    if not (args.ratings or args.watched):
        sys.exit("Pass --ratings and/or --watched (from the Letterboxd export zip).")
    stats = import_export(conn, _tmdb(conn, settings), args.ratings, args.watched, args.unmatched_report)
    print(
        f"{stats['total']} films: {stats['exact']} exact matches, {stats['fuzzy']} fuzzy (title differs, same year), "
        f"{stats['cached']} already mapped, {stats['unmatched']} unmatched."
    )
    if stats["unmatched"] or conn.execute("SELECT COUNT(*) FROM unmatched").fetchone()[0]:
        print(f"Unmatched films written to {args.unmatched_report}. Fix with: snob match <letterboxd_uri> <tmdb_id>")
    if stats["fuzzy"]:
        print("Review fuzzy matches with: snob fuzzy-matches")


def cmd_match(conn, settings, args):
    from .letterboxd_csv import manual_match

    manual_match(conn, _tmdb(conn, settings), args.letterboxd_uri, args.tmdb_id)
    print("Matched.")


def cmd_fuzzy_matches(conn, settings, args):
    rows = conn.execute(
        """SELECT l.letterboxd_uri, m.title, m.year, m.tmdb_id FROM letterboxd_map l
           JOIN movies m USING (tmdb_id) WHERE l.method='fuzzy' ORDER BY m.title"""
    ).fetchall()
    for r in rows:
        print(f"{r['letterboxd_uri']}  ->  {r['title']} ({r['year']})  https://www.themoviedb.org/movie/{r['tmdb_id']}")
    print(f"{len(rows)} fuzzy matches. Correct any with: snob match <letterboxd_uri> <tmdb_id>")


def cmd_sync_rss(conn, settings, args):
    from . import rss

    user = args.user or settings.letterboxd_user
    if not user:
        sys.exit("Set LETTERBOXD_USER or pass --user.")
    new, ids = rss.sync(conn, user)
    print(f"{new} new diary entries.")
    if new and settings.has_tmdb:
        from .enrich import enrich

        # Fill in details for newly logged films right away; embedding waits for the nightly job.
        missing = [i for i in ids if not conn.execute("SELECT 1 FROM movies WHERE tmdb_id=? AND detailed=1", (i,)).fetchone()]
        enrich(conn, _tmdb(conn, settings), missing)


def cmd_build_pool(conn, settings, args):
    from .enrich import build_candidate_pool

    counts = build_candidate_pool(
        conn, _tmdb(conn, settings),
        top_rated_pages=args.top_rated_pages, popular_pages=args.popular_pages, rec_pages=args.rec_pages,
    )
    total = conn.execute("SELECT COUNT(DISTINCT tmdb_id) FROM candidates").fetchone()[0]
    print(f"Added {counts}. Pool size: {total} films.")


def cmd_enrich(conn, settings, args):
    from .enrich import enrich

    n = enrich(conn, _tmdb(conn, settings))
    print(f"Enriched {n} films.")


def cmd_embed(conn, settings, args):
    from .embed import embed_missing, sentence_transformer_encoder

    n = embed_missing(conn, sentence_transformer_encoder(settings.embed_model), reembed=args.reembed)
    print(f"Embedded {n} films.")


def cmd_recommend(conn, settings, args):
    from . import recommend

    if args.if_stale and not recommend.is_stale(conn, recommend.latest_cached(conn)):
        print("Recommendations are up to date.")
        return
    tmdb = _tmdb(conn, settings) if settings.has_tmdb else None
    payload = recommend.generate(conn, settings, use_llm=not args.no_llm, tmdb=tmdb)
    if not payload["items"]:
        print("No candidates to recommend yet: run build-pool, enrich and embed first.")
    if payload["error"]:
        print(f"Note: {payload['error']}")
    for n, it in enumerate(payload["items"], 1):
        print(f"{n:2}. {it['title']} ({it['year']}) — {it['reason']}")


def cmd_evaluate(conn, settings, args):
    from .evaluate import evaluate
    from .scoring import Weights

    weights = Weights.from_json(args.weights or settings.weights_json)
    try:
        result = evaluate(conn, weights=weights, fraction=args.fraction, k=args.k, trials=args.trials, seed=args.seed)
    except ValueError as e:
        sys.exit(f"Can't evaluate yet: {e}. Import ratings, then run enrich and embed.")
    print(result.report())


def cmd_weekly(conn, settings, args):
    """The TMDB-heavy job: refresh and prune the pool, fetch new and outdated details, embed, regenerate."""
    from .enrich import build_candidate_pool, enrich

    cmd_backup(conn, settings, argparse.Namespace(dir=Path("data/backups"), keep=14))
    tmdb = _tmdb(conn, settings)
    counts = build_candidate_pool(conn, tmdb, top_rated_pages=args.top_rated_pages, popular_pages=args.popular_pages)
    print(f"Pool: added {counts}.")
    print(f"Enriched {enrich(conn, tmdb)} films.")
    cmd_embed(conn, settings, argparse.Namespace(reembed=False))
    # Always regenerate: the pool changed even if your ratings didn't.
    cmd_recommend(conn, settings, argparse.Namespace(if_stale=False, no_llm=False))
    print(f"{tmdb.requests_made} TMDB requests.")


def cmd_nightly(conn, settings, args):
    """Light job: TMDB recommendations for new favourites, details for films that have none, embed,
    regenerate only if ratings or feedback changed. On a night with nothing new, it makes no TMDB requests."""
    from .enrich import add_recommendations, enrich, new_favourites

    cmd_backup(conn, settings, argparse.Namespace(dir=Path("data/backups"), keep=14))
    tmdb = _tmdb(conn, settings)
    seeds = new_favourites(conn)
    if seeds:
        print(f"Added {add_recommendations(conn, tmdb, seeds)} TMDB recommendations for {len(seeds)} new favourites.")
    print(f"Enriched {enrich(conn, tmdb, max_refresh=0)} films.")
    cmd_embed(conn, settings, argparse.Namespace(reembed=False))
    cmd_recommend(conn, settings, argparse.Namespace(if_stale=True, no_llm=False))
    print(f"{tmdb.requests_made} TMDB requests.")


def cmd_unmatched(conn, settings, args):
    for r in conn.execute("SELECT * FROM unmatched ORDER BY name"):
        print(f"{r['letterboxd_uri']}  {r['name']} ({r['year']})  rating={r['rating']}  [{r['reason']}]")


def cmd_snapshot(conn, settings, args):
    """Consistent copy of the database (safe while the app runs), e.g. to scp to the Pi."""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dest = sqlite3.connect(args.out)
    conn.backup(dest)
    dest.close()
    print(f"Wrote {args.out}")


def cmd_backup(conn, settings, args):
    """Dated snapshot in a backup folder, keeping the newest `keep`. Run nightly; copy the folder off the Pi too."""
    from datetime import datetime

    args.dir.mkdir(parents=True, exist_ok=True)
    out = args.dir / f"snob-{datetime.now():%Y%m%d-%H%M%S}.db"
    dest = sqlite3.connect(out)
    conn.backup(dest)
    dest.close()
    old = sorted(args.dir.glob("snob-*.db"))[: -args.keep] if args.keep > 0 else []
    for f in old:
        f.unlink()
    print(f"Backed up to {out} ({len(old)} old backups removed)")


def cmd_export(conn, settings, args):
    """Letterboxd-importable CSV (letterboxd.com/import), so your diary is never locked in."""
    import csv

    from . import library

    rows = library.watchlist(conn) if args.watchlist else library.my_films(conn, "recent")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if args.watchlist:
            w.writerow(["tmdbID", "Title", "Year"])
            w.writerows([m["tmdb_id"], m["title"], m["year"] or ""] for m in rows)
        else:
            w.writerow(["tmdbID", "Title", "Year", "Rating", "WatchedDate"])
            w.writerows(
                [m["tmdb_id"], m["title"], m["year"] or "", m["my_rating"] if m["my_rating"] is not None else "",
                 m["my_watched_date"] or ""]
                for m in rows
            )
    print(f"Wrote {len(rows)} films to {args.out}")


def cmd_export_diary(conn, settings, args):
    """Your diary (ratings, watched dates, watchlist, dismissals) as a small pasteable text block.
    Everything else (pool, details, embeddings) can be rebuilt with `snob weekly`."""
    import base64
    import gzip
    import json

    diary = {
        "v": 1,
        "ratings": [list(r) for r in conn.execute("SELECT tmdb_id, rating, watched_date, source FROM ratings")],
        "feedback": [list(r) for r in conn.execute("SELECT tmdb_id, kind, created_at FROM feedback")],
        "letterboxd_map": [list(r) for r in conn.execute("SELECT letterboxd_uri, tmdb_id, method FROM letterboxd_map")],
    }
    blob = base64.encodebytes(gzip.compress(json.dumps(diary, separators=(",", ":")).encode())).decode()
    print("# Paste this into the Pi's terminal, in ~/snob:")
    print("cat > diary.txt <<'EOF'")
    print(blob.strip())
    print("EOF")
    print("docker exec -i snob snob import-diary < diary.txt")


def cmd_import_diary(conn, settings, args):
    import base64
    import binascii
    import gzip
    import json

    from .enrich import ensure_movie

    raw = (open(args.file).read() if args.file != "-" else sys.stdin.read()).strip()
    try:
        diary = json.loads(raw) if raw.startswith("{") else json.loads(gzip.decompress(base64.b64decode(raw)))
    except (binascii.Error, OSError, ValueError) as e:
        sys.exit(f"Couldn't read the diary ({e}). Paste the whole block, including every line.")
    tmdb = _tmdb(conn, settings)
    missing = 0
    for tmdb_id, rating, watched_date, source in diary["ratings"]:
        if not ensure_movie(conn, tmdb, tmdb_id):
            conn.execute("INSERT OR IGNORE INTO movies(tmdb_id, title, detailed) VALUES (?, '?', 0)", (tmdb_id,))
            missing += 1
        conn.execute(
            """INSERT INTO ratings(tmdb_id, rating, watched_date, source) VALUES (?, ?, ?, ?)
               ON CONFLICT(tmdb_id) DO UPDATE SET rating=excluded.rating, watched_date=excluded.watched_date,
                   source=excluded.source, updated_at=datetime('now')""",
            (tmdb_id, rating, watched_date, source),
        )
    added_feedback = 0
    for tmdb_id, kind, created_at in diary["feedback"]:
        if not conn.execute("SELECT 1 FROM feedback WHERE tmdb_id=? AND kind=?", (tmdb_id, kind)).fetchone():
            ensure_movie(conn, tmdb, tmdb_id)
            conn.execute("INSERT INTO feedback(tmdb_id, kind, created_at) VALUES (?, ?, ?)", (tmdb_id, kind, created_at))
            added_feedback += 1
    conn.executemany("INSERT OR IGNORE INTO letterboxd_map(letterboxd_uri, tmdb_id, method) VALUES (?, ?, ?)",
                     diary.get("letterboxd_map", []))
    conn.commit()
    print(f"Imported {len(diary['ratings'])} films and {added_feedback} watchlist/feedback entries.")
    if missing:
        print(f"{missing} films couldn't be fetched from TMDB; the nightly job will retry them.")
    print("Next: ./jobs.sh weekly   (builds the candidate pool and embeddings; takes a while the first time)")


def cmd_ask(conn, settings, args):
    """Try a prompt from the terminal (same pipeline as the box on "For you")."""
    from .ask import ask

    if settings.rerank_provider is None:
        sys.exit("No AI model configured: set OPENROUTER_API_KEY, GEMINI_API_KEY or ANTHROPIC_API_KEY.")
    print(f"Asking {settings.rerank_provider} ({settings.rerank_model.split(',')[0]})...")
    result = ask(conn, settings, " ".join(args.prompt), tmdb=_tmdb(conn, settings), use_cache=not args.fresh)
    if result["error"]:
        sys.exit(result["error"])
    print(f"Understood as: {result['summary']}  [answered by {result['model']}]")
    if result.get("cached"):
        print("(from the 24-hour cache; add --fresh to ask again)")
    elif result.get("timing"):
        print(f"Took {result['timing']['model']}s for the model, {result['timing']['tmdb']}s for TMDB")
    for n, it in enumerate(result["items"], 1):
        print(f"{n:2}. {it['title']} ({it['year']}) — {it['director']}")
        if it["reason"]:
            print(f"      {it['reason']}")


def cmd_serve(conn, settings, args):
    import uvicorn

    conn.close()
    uvicorn.run("snob.web:app_factory", factory=True, host=args.host, port=args.port, proxy_headers=True,
                forwarded_allow_ips="*")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="snob", description="Personal movie recommender")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("import-csv", help="backfill from a Letterboxd export")
    s.add_argument("--ratings", type=Path, help="ratings.csv")
    s.add_argument("--watched", type=Path, help="watched.csv")
    s.add_argument("--unmatched-report", type=Path, default=Path("data/unmatched.csv"))
    s.set_defaults(func=cmd_import_csv)

    s = sub.add_parser("match", help="manually map a Letterboxd film to a TMDB id")
    s.add_argument("letterboxd_uri")
    s.add_argument("tmdb_id", type=int)
    s.set_defaults(func=cmd_match)

    sub.add_parser("unmatched", help="list films the CSV import couldn't match").set_defaults(func=cmd_unmatched)
    sub.add_parser("fuzzy-matches", help="list matches made on year only, for review").set_defaults(func=cmd_fuzzy_matches)

    s = sub.add_parser("sync-rss", help="pull new diary entries from Letterboxd RSS")
    s.add_argument("--user")
    s.set_defaults(func=cmd_sync_rss)

    def pool_args(s):
        s.add_argument("--top-rated-pages", type=int, default=250)
        s.add_argument("--popular-pages", type=int, default=10)

    s = sub.add_parser("build-pool", help="fetch the candidate pool from TMDB")
    pool_args(s)
    s.add_argument("--rec-pages", type=int, default=2)
    s.set_defaults(func=cmd_build_pool)

    s = sub.add_parser("enrich", help="fetch TMDB details for new films, and refresh ones that are due")
    s.set_defaults(func=cmd_enrich)

    s = sub.add_parser("embed", help="embed plots of films that have no vector yet")
    s.add_argument("--reembed", action="store_true", help="recompute all vectors")
    s.set_defaults(func=cmd_embed)

    s = sub.add_parser("recommend", help="generate (and cache) recommendations")
    s.add_argument("--if-stale", action="store_true", help="only if ratings/feedback changed")
    s.add_argument("--no-llm", action="store_true", help="skip the LLM rerank")
    s.set_defaults(func=cmd_recommend)

    s = sub.add_parser("evaluate", help="offline recall@K on hidden 4.5-5 star films")
    s.add_argument("--fraction", type=float, default=0.15)
    s.add_argument("--k", type=int, default=50)
    s.add_argument("--trials", type=int, default=5)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--weights", help='JSON overrides, e.g. \'{"director": 0.5}\'')
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("weekly", help="build-pool + enrich + embed + recommend (the TMDB-heavy job)")
    pool_args(s)
    s.set_defaults(func=cmd_weekly)

    s = sub.add_parser("nightly", help="recommendations for new favourites + embed + recommend --if-stale")
    s.set_defaults(func=cmd_nightly)

    s = sub.add_parser("backup", help="dated database backup with rotation (also run by `nightly` and `weekly`)")
    s.add_argument("--dir", type=Path, default=Path("data/backups"))
    s.add_argument("--keep", type=int, default=14)
    s.set_defaults(func=cmd_backup)

    sub.add_parser("export-diary", help="print your diary as a pasteable text block (for moving to the Pi)") \
        .set_defaults(func=cmd_export_diary)
    s = sub.add_parser("import-diary", help="import a diary block made by export-diary")
    s.add_argument("file", nargs="?", default="-", help="file with the block (default: stdin)")
    s.set_defaults(func=cmd_import_diary)

    s = sub.add_parser("ask", help='recommendations from a prompt, e.g. snob ask "a nouvelle vague film"')
    s.add_argument("prompt", nargs="+")
    s.add_argument("--fresh", action="store_true", help="ignore the 24-hour cache")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("export", help="export your films (or watchlist) as a Letterboxd-importable CSV")
    s.add_argument("out", type=Path)
    s.add_argument("--watchlist", action="store_true")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("snapshot", help="copy the database safely")
    s.add_argument("out", type=Path)
    s.set_defaults(func=cmd_snapshot)

    s = sub.add_parser("serve", help="run the web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    conn = connect(settings.db_path)
    try:
        args.func(conn, settings, args)
    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
