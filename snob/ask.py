"""Recommendations from a natural-language prompt ("a nouvelle vague film", "well rated whodunnit").

1. The LLM turns the prompt into a plan: specific films it knows fit, plus TMDB /discover filters.
2. Both are resolved on TMDB (so results aren't limited to the candidate pool).
3. Films you've watched or dismissed are dropped; the rest are ranked by how well they match the
   prompt and by your own taste (the same scorer as "For you").
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .db import feedback_ids, load_ratings
from .enrich import upsert_basic, upsert_details
from .letterboxd_csv import normalize_title
from .llm import LLMError, call_from_settings
from .scoring import Weights, load_movies, score_candidates
from .tmdb import TMDB, TMDBError

log = logging.getLogger(__name__)

MAX_TITLES = 15
PARALLEL = 8          # concurrent TMDB requests
MAX_DETAILED = 40      # films we fetch full details for (director/country/cast) before ranking
RESULTS = 12
CACHE_HOURS = 24

SYSTEM = """You are a film expert helping one person find films to watch. Turn their request into \
a search plan:

1. "titles": up to 15 real, existing films that genuinely satisfy the request, best fits first, with \
the release year and a one-sentence reason (under 15 words) saying how the film fits the request. \
Skip films listed as already watched. Prefer well-regarded films unless the request says otherwise. \
Never invent films.
2. "filters": TMDB discover filters that capture the request, to find more matches:
   - genres: TMDB genre names that every result must have (often empty), e.g. "Mystery".
   - keywords: TMDB-style keyword phrases, e.g. "whodunit", "french new wave", "heist", "time loop".
   - countries: ISO 3166-1 codes of production country, e.g. "FR". original_language: ISO 639-1 or "".
   - year_from / year_to: 0 when unconstrained.
   - min_rating (TMDB 0-10 average) and min_votes: use them for "well rated", "acclaimed", "best", \
"hidden gem" (lower votes) and so on; 0 when unconstrained.
3. "summary": a short phrase (under 12 words) describing how you understood the request."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "titles": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "year": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["title", "year", "reason"],
                "additionalProperties": False,
            },
        },
        "filters": {
            "type": "object",
            "properties": {
                "genres": {"type": "array", "items": {"type": "string"}},
                "keywords": {"type": "array", "items": {"type": "string"}},
                "countries": {"type": "array", "items": {"type": "string"}},
                "original_language": {"type": "string"},
                "year_from": {"type": "integer"},
                "year_to": {"type": "integer"},
                "min_rating": {"type": "number"},
                "min_votes": {"type": "integer"},
            },
            "required": ["genres", "keywords", "countries", "original_language", "year_from", "year_to",
                         "min_rating", "min_votes"],
            "additionalProperties": False,
        },
    },
    "required": ["summary", "titles", "filters"],
    "additionalProperties": False,
}


@dataclass
class Candidate:
    tmdb_id: int
    relevance: float
    reason: str | None = None
    sources: set[str] = field(default_factory=set)


def normalize_prompt(prompt: str) -> str:
    return " ".join(prompt.lower().split())


def build_user_prompt(prompt: str, watched_titles: list[str]) -> str:
    seen = "; ".join(watched_titles[:300]) or "(none)"
    return f"<request>{prompt}</request>\n\n<already_watched>{seen}</already_watched>"


def plan_query(settings, prompt: str, watched_titles: list[str], *, client=None, meta: dict | None = None) -> dict:
    raw = call_from_settings(settings, SYSTEM, build_user_prompt(prompt, watched_titles), PLAN_SCHEMA, client=client,
                             meta=meta)
    if not isinstance(raw, dict):
        raise LLMError("model returned an unexpected answer")
    titles = []
    for t in raw.get("titles") or []:
        if isinstance(t, dict) and isinstance(t.get("title"), str) and t["title"].strip():
            year = t.get("year")
            titles.append({
                "title": t["title"].strip(),
                "year": year if isinstance(year, int) and 1880 < year < 2100 else None,
                "reason": t.get("reason") if isinstance(t.get("reason"), str) else "",
            })
    filters = raw.get("filters") if isinstance(raw.get("filters"), dict) else {}
    return {"summary": str(raw.get("summary") or ""), "titles": titles[:MAX_TITLES], "filters": filters}


def local_title_index(conn: sqlite3.Connection) -> dict[str, list[tuple[int, int | None, int]]]:
    """Normalised title (and original title) -> [(tmdb_id, year, vote_count)] for every film we already have."""
    index: dict[str, list[tuple[int, int | None, int]]] = {}
    for tmdb_id, title, original, year, votes in conn.execute(
        "SELECT tmdb_id, title, original_title, year, vote_count FROM movies"
    ):
        for name in {normalize_title(title or ""), normalize_title(original or "")} - {""}:
            index.setdefault(name, []).append((tmdb_id, year, votes or 0))
    return index


def resolve_local(index: dict, title: str, year: int | None) -> int | None:
    """Same rule as resolve_title (title must match, year within 2), against films already stored locally."""
    matches = [
        (abs((y or year or 0) - (year or 0)), -votes, tmdb_id)
        for tmdb_id, y, votes in index.get(normalize_title(title), [])
        if not year or y is None or abs(y - year) <= 2
    ]
    return min(matches)[2] if matches else None


def resolve_title(tmdb: TMDB, title: str, year: int | None) -> dict | None:
    """The TMDB film the model meant, or None. The title must match (title or original title);
    a same-year film with a different title is never accepted, since the model's reason would
    then be shown on the wrong film."""
    target = normalize_title(title)

    def year_of(r: dict) -> int | None:
        y = (r.get("release_date") or "")[:4]
        return int(y) if y.isdigit() else None

    searches = ([{"primary_release_year": year}] if year else []) + [{}]
    for kwargs in searches:
        results = tmdb.search_movie(title, **kwargs)
        same_title = [
            r for r in results
            if target in (normalize_title(r.get("title") or ""), normalize_title(r.get("original_title") or ""))
        ]
        if year:
            # The model's year can be a year or two off (festival vs. release date).
            same_title = [r for r in same_title if year_of(r) is None or abs(year_of(r) - year) <= 2]
        if same_title:
            return min(same_title, key=lambda r: (abs((year_of(r) or year or 0) - (year or 0)), -(r.get("vote_count") or 0)))
    return None


def discover_params(tmdb: TMDB, filters: dict) -> dict | None:
    """TMDB /discover parameters from the model's filters, or None if it gave no usable filter."""
    params: dict = {}
    names = {v.lower(): k for k, v in tmdb.genres().items()}
    genre_ids = [str(names[g.lower()]) for g in filters.get("genres") or [] if isinstance(g, str) and g.lower() in names]
    if genre_ids:
        params["with_genres"] = ",".join(genre_ids)
    keyword_ids = []
    for kw in (filters.get("keywords") or [])[:5]:
        if not isinstance(kw, str) or not kw.strip():
            continue
        hits = tmdb.search_keyword(kw.strip())
        exact = [h for h in hits if h.get("name", "").lower() == kw.strip().lower()]
        if exact or hits:
            keyword_ids.append(str((exact or hits)[0]["id"]))
    if keyword_ids:
        params["with_keywords"] = "|".join(keyword_ids)
    countries = [c.upper() for c in filters.get("countries") or [] if isinstance(c, str) and len(c) == 2]
    if countries:
        params["with_origin_country"] = "|".join(countries)
    lang = filters.get("original_language")
    if isinstance(lang, str) and len(lang) == 2:
        params["with_original_language"] = lang.lower()
    if isinstance(filters.get("year_from"), int) and filters["year_from"] > 1880:
        params["primary_release_date.gte"] = f"{filters['year_from']}-01-01"
    if isinstance(filters.get("year_to"), int) and filters["year_to"] > 1880:
        params["primary_release_date.lte"] = f"{filters['year_to']}-12-31"
    min_rating = filters.get("min_rating") if isinstance(filters.get("min_rating"), (int, float)) else 0
    min_votes = filters.get("min_votes") if isinstance(filters.get("min_votes"), int) else 0
    if not params and not min_rating:
        return None
    if min_rating:
        params["vote_average.gte"] = min_rating
        params["sort_by"] = "vote_average.desc"
        params["vote_count.gte"] = max(min_votes, 200)  # avoid 10/10s with three votes
    else:
        params["sort_by"] = "vote_count.desc"
        params["vote_count.gte"] = max(min_votes, 30)
    return params


def _discover(tmdb: TMDB, params: dict) -> list[dict]:
    results: list[dict] = []
    for page in (1, 2):
        data = tmdb.discover(params, page)
        results += data.get("results", [])
        if page >= data.get("total_pages", 0):
            break
    return results


def gather(tmdb: TMDB, conn: sqlite3.Connection, plan: dict) -> dict[int, Candidate]:
    genre_names = tmdb.genres()
    cands: dict[int, Candidate] = {}
    titles = plan["titles"]

    # Films we already have locally need no TMDB search; only the rest are looked up.
    index = local_title_index(conn)
    local = [resolve_local(index, t["title"], t["year"]) for t in titles]

    def resolve(t: dict) -> dict | None:
        try:
            return resolve_title(tmdb, t["title"], t["year"])
        except TMDBError as e:
            log.info("resolve %r: %s", t["title"], e)
            return None

    to_search = [t for t, hit in zip(titles, local) if hit is None]
    with ThreadPoolExecutor(PARALLEL) as pool:  # network in parallel, database writes below on this thread
        found = iter(list(pool.map(resolve, to_search)))
    for i, t in enumerate(titles):
        if local[i] is not None:
            tmdb_id = local[i]
        else:
            hit = next(found)
            if not hit or hit.get("adult"):
                continue
            upsert_basic(conn, hit, genre_names)
            tmdb_id = hit["id"]
        c = cands.setdefault(tmdb_id, Candidate(tmdb_id, 0.0))
        c.relevance = max(c.relevance, 1.0 - 0.5 * i / max(len(titles), 1))
        c.reason = c.reason or t["reason"] or None
        c.sources.add("named")

    results: list[dict] = []
    try:
        params = discover_params(tmdb, plan["filters"])
        if params:
            results = _discover(tmdb, params)
            if not results and "with_keywords" in params:
                # Keyword matching is the most fragile filter: retry without it.
                results = _discover(tmdb, {k: v for k, v in params.items() if k != "with_keywords"})
    except TMDBError as e:
        log.info("discover: %s", e)
    for i, r in enumerate(results):
        if r.get("adult"):
            continue
        upsert_basic(conn, r, genre_names)
        c = cands.setdefault(r["id"], Candidate(r["id"], 0.0))
        c.relevance = max(c.relevance, 0.6 - 0.4 * i / max(len(results), 1))
        if "named" in c.sources:
            c.relevance += 0.2  # both the model and the filters agree
        c.sources.add("filters")
    conn.commit()
    return cands


def fetch_details(conn: sqlite3.Connection, tmdb: TMDB, ids: list[int]) -> None:
    """Full details (director, country, cast) for films that lack them, fetched in parallel."""
    known = {r[0] for r in conn.execute(
        f"SELECT tmdb_id FROM movies WHERE detailed=1 AND countries IS NOT NULL AND tmdb_id IN ({','.join('?' * len(ids))})",
        ids,
    )} if ids else set()
    missing = [i for i in ids if i not in known]

    def fetch(tmdb_id: int) -> dict | None:
        try:
            return tmdb.movie(tmdb_id)
        except TMDBError as e:
            log.info("details for %s: %s", tmdb_id, e)
            return None

    with ThreadPoolExecutor(PARALLEL) as pool:
        details = list(pool.map(fetch, missing))
    for d in details:
        if d:
            upsert_details(conn, d)
    conn.commit()


def ask(
    conn: sqlite3.Connection,
    settings,
    prompt: str,
    *,
    tmdb: TMDB,
    client=None,
    use_cache: bool = True,
) -> dict:
    """Returns {prompt, summary, items, error, generated_at, model}. Never raises for LLM/TMDB failures."""
    prompt = prompt.strip()[:300]
    key = f"{settings.rerank_provider}:{settings.rerank_model}:{normalize_prompt(prompt)}"
    if use_cache:
        row = conn.execute(
            "SELECT payload FROM ask_cache WHERE key=? AND created_at > datetime('now', ?)", (key, f"-{CACHE_HOURS} hours")
        ).fetchone()
        if row:
            return {**json.loads(row[0]), "cached": True}

    ratings = load_ratings(conn)
    watched_movies = load_movies(conn, set(ratings))
    watched_titles = [f"{m['title']} ({m.get('year') or '?'})" for m in watched_movies.values()]
    result = {"prompt": prompt, "summary": "", "items": [], "error": None,
              "model": settings.rerank_model.split(",")[0],
              "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta: dict = {}
    started = time.monotonic()
    try:
        plan = plan_query(settings, prompt, watched_titles, client=client, meta=meta)
        result["model"] = meta.get("model", result["model"])
    except Exception as e:  # quota, network, bad JSON: show it, don't crash the page
        log.warning("ask plan failed: %s", e)
        result["error"] = str(e) if isinstance(e, LLMError) else f"{type(e).__name__}: {e}"
        return result
    result["summary"] = plan["summary"]
    t_plan = time.monotonic() - started
    t_tmdb = time.monotonic()

    cands = gather(tmdb, conn, plan)
    excluded = set(ratings) | feedback_ids(conn, "not_interested")
    order = sorted((c for c in cands.values() if c.tmdb_id not in excluded), key=lambda c: -c.relevance)[:MAX_DETAILED]
    fetch_details(conn, tmdb, [c.tmdb_id for c in order])
    result["timing"] = {"model": round(t_plan, 1), "tmdb": round(time.monotonic() - t_tmdb, 1)}

    weights = Weights.from_json(settings.weights_json)
    taste = {s.tmdb_id: s for s in score_candidates(
        conn, ratings, weights=weights, universe={c.tmdb_id for c in order}, excluded=excluded
    )}
    movies = load_movies(conn, {c.tmdb_id for c in order})
    ranked = sorted(
        (c for c in order if c.tmdb_id in movies),
        # The prompt decides what qualifies; your taste decides the order among good matches.
        key=lambda c: -(1.5 * c.relevance + (taste[c.tmdb_id].score if c.tmdb_id in taste else 0.0)),
    )[:RESULTS]
    for c in ranked:
        m = movies[c.tmdb_id]
        s = taste.get(c.tmdb_id)
        taste_reason = next((r for r in (s.reasons if s else []) if not r.startswith("Caution")), None)
        result["items"].append({
            "tmdb_id": c.tmdb_id, "title": m["title"], "year": m.get("year"), "poster_path": m.get("poster_path"),
            "overview": m.get("overview"), "director": m.get("director"), "countries": m.get("countries", []),
            "genres": m.get("genres", []), "runtime": m.get("runtime"),
            "reason": c.reason, "taste": taste_reason,
        })
    if not result["items"]:
        result["error"] = "Nothing found that you haven't already seen. Try rephrasing."
    else:
        # Only successful answers are cached, so a failed attempt can simply be retried.
        conn.execute("INSERT OR REPLACE INTO ask_cache(key, payload, created_at) VALUES (?, ?, datetime('now'))",
                     (key, json.dumps(result)))
        conn.commit()
    return result
