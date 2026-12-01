"""Pipeline: score -> top 30 -> LLM rerank -> top 10, cached in `recommendation_cache`."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone

from .config import Settings
from .db import data_version, feedback_ids, load_ratings
from .rerank import PICK_COUNT, llm_rerank
from .scoring import Weights, load_movies, score_candidates

log = logging.getLogger(__name__)

RERANK_POOL = 30


def diversify(conn: sqlite3.Connection, scored: list, n: int, max_per_director: int) -> list:
    """Top `n` in score order, with at most `max_per_director` films per director
    (so a few favourite auteurs don't fill the whole list). 0 disables the cap."""
    if max_per_director <= 0:
        return scored[:n]
    picked, per_director = [], {}
    window = scored[: n * 10]
    directors ={i: (m.get("director") or "") for i, m in load_movies(conn, {s.tmdb_id for s in window}).items()}
    for s in window:
        d = directors.get(s.tmdb_id, "")
        if d and per_director.get(d, 0) >= max_per_director:
            continue
        per_director[d] = per_director.get(d, 0) + 1
        picked.append(s)
        if len(picked) == n:
            break
    return picked


def latest_cached(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute("SELECT payload FROM recommendation_cache ORDER BY id DESC LIMIT 1").fetchone()
    return json.loads(row[0]) if row else None


def is_stale(conn: sqlite3.Connection, payload: dict | None) -> bool:
    return payload is None or payload.get("data_version") != data_version(conn)


def generate(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    use_llm: bool = True,
    tmdb=None,
    llm_client=None,
) -> dict:
    version = data_version(conn)
    ratings = load_ratings(conn)
    weights = Weights.from_json(settings.weights_json)
    scored = score_candidates(conn, ratings, weights=weights)
    top = diversify(conn, scored, RERANK_POOL, weights.max_per_director)
    movies = load_movies(conn, {s.tmdb_id for s in top} | {i for i, r in ratings.items() if r is not None})

    error = None
    provider = settings.for_you_llm if use_llm else None
    meta = {"model": settings.rerank_model.split(",")[0]}
    if provider and top:
        picks, error = llm_rerank(
            top, ratings, movies, provider=provider, model=settings.rerank_model, effort=settings.llm_effort,
            ollama_host=settings.ollama_host, api_key=settings.gemini_api_key, client=llm_client, meta=meta,
        )
    else:
        from .rerank import fallback_picks

        picks = fallback_picks(top, set(), PICK_COUNT)
        if use_llm and settings.llm_provider == "anthropic" and not settings.has_anthropic:
            error = "ANTHROPIC_API_KEY not set; showing scoring order"

    by_id = {s.tmdb_id: s for s in top}
    items = []
    for p in picks:
        m, s = movies[p.tmdb_id], by_id[p.tmdb_id]
        items.append(
            {
                "tmdb_id": p.tmdb_id,
                "title": m["title"],
                "year": m.get("year"),
                "poster_path": m.get("poster_path"),
                "overview": m.get("overview"),
                "director": m.get("director"),
                "countries": m.get("countries", []),
                "genres": m.get("genres", []),
                "runtime": m.get("runtime"),
                "vote_average": m.get("vote_average"),
                "reason": p.reason,
                "reason_by_llm": p.by_llm,
                "score": s.score,
                "signals": s.reasons[:3],
                "providers": _providers(tmdb, p.tmdb_id, settings.region),
            }
        )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_version": version,
        "model": meta["model"] if any(p.by_llm for p in picks) else None,
        "error": error,
        "items": items,
    }
    conn.execute("INSERT INTO recommendation_cache(payload) VALUES (?)", (json.dumps(payload),))
    # Keep a short history only.
    conn.execute("DELETE FROM recommendation_cache WHERE id NOT IN (SELECT id FROM recommendation_cache ORDER BY id DESC LIMIT 20)")
    conn.commit()
    return payload


def _providers(tmdb, tmdb_id: int, region: str) -> list[dict]:
    """Streaming availability (subscription services) in `region`, via TMDB/JustWatch."""
    if tmdb is None:
        return []
    try:
        data = tmdb.watch_providers(tmdb_id, region)
    except Exception as e:
        log.info("watch providers for %s: %s", tmdb_id, e)
        return []
    return [{"name": p["provider_name"], "logo_path": p.get("logo_path")} for p in data.get("flatrate", [])][:4]


def visible_items(conn: sqlite3.Connection, payload: dict | None) -> list[dict]:
    """Cached items minus anything rated or given feedback since the cache was built."""
    if not payload:
        return []
    hidden = set(load_ratings(conn)) | feedback_ids(conn)
    return [it for it in payload["items"] if it["tmdb_id"] not in hidden]
