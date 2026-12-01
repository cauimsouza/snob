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

    n = enrich(conn, _tmdb(conn, settings), stale_days=args.stale_days)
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


def cmd_nightly(conn, settings, args):
    """Refresh the pool (incl. recommendations for newly liked films), enrich, embed, regenerate if stale."""
    from .enrich import build_candidate_pool, enrich

    cmd_backup(conn, settings, argparse.Namespace(dir=Path("data/backups"), keep=14))
    tmdb = _tmdb(conn, settings)
    build_candidate_pool(conn, tmdb, top_rated_pages=args.top_rated_pages, popular_pages=args.popular_pages)
    print(f"Enriched {enrich(conn, tmdb)} films.")
    cmd_embed(conn, settings, argparse.Namespace(reembed=False))
    cmd_recommend(conn, settings, argparse.Namespace(if_stale=True, no_llm=False))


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
        s.add_argument("--popular-pages", type=int, default=50)

    s = sub.add_parser("build-pool", help="fetch the candidate pool from TMDB")
    pool_args(s)
    s.add_argument("--rec-pages", type=int, default=2)
    s.set_defaults(func=cmd_build_pool)

    s = sub.add_parser("enrich", help="fetch TMDB details for rated and candidate films")
    s.add_argument("--stale-days", type=int, default=60)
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

    s = sub.add_parser("nightly", help="build-pool + enrich + embed + recommend --if-stale")
    pool_args(s)
    s.set_defaults(func=cmd_nightly)

    s = sub.add_parser("backup", help="dated database backup with rotation (also run by `nightly`)")
    s.add_argument("--dir", type=Path, default=Path("data/backups"))
    s.add_argument("--keep", type=int, default=14)
    s.set_defaults(func=cmd_backup)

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
