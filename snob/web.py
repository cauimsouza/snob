"""FastAPI + Jinja2 + HTMX web UI."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Iterator

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import ask as ask_mod
from . import library, recommend
from .config import Settings, get_settings
from .db import connect, get_movie, load_ratings
from .enrich import SHORT_COUNTRY, ensure_movie
from .scoring import load_movies
from .tmdb import TMDBError

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
FEEDBACK_KINDS = {"seen", "not_interested", "want_to_watch"}
FILM_ACTIONS = {"rate", "watched", "unrate", "unwatch", "date", "watchlist-add", "watchlist-remove",
                "not-interested", "interested"}


def _parse_rating(raw: str) -> float | None:
    if not raw:
        return None
    try:
        return library.check_rating(float(raw))
    except ValueError:
        raise HTTPException(400, "rating must be 0.5-5 in half stars")


def stars(r: float | None) -> str:
    if r is None:
        return ""
    return "★" * int(r) + ("½" if r % 1 else "")


def rating_label(r: float | None) -> str:
    """4.5 -> '4½', 1.0 -> '1'."""
    if r is None:
        return ""
    return f"{int(r) or ''}{'½' if r % 1 else ''}"


def nice_date(value: str | None) -> str:
    """'2026-01-01' (or an ISO datetime) -> '1 Jan 2026'."""
    if not value:
        return ""
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    return f"{d.day} {d:%b %Y}"


def nice_datetime(value: str | None) -> str:
    """ISO datetime -> '1 Jan 2026, 16:40'."""
    if not value:
        return ""
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    return f"{d.day} {d:%b %Y, %H:%M}"


def asset_version() -> str:
    """Changes whenever a static file changes, so browsers never reuse a stale stylesheet."""
    h = hashlib.sha1()
    for f in sorted((HERE / "static").iterdir()):
        h.update(f.name.encode())
        h.update(str(f.stat().st_mtime_ns).encode())
    return h.hexdigest()[:10]


def create_app(settings: Settings | None = None, *, tmdb_factory=None, llm_client=None,
               access_verifier=None) -> FastAPI:
    settings = settings or get_settings()
    connect(settings.db_path).close()  # create schema once

    app = FastAPI(title="snob", root_path=settings.root_path, docs_url=None, redoc_url=None)
    if access_verifier is not None or (settings.cf_access_team_domain and settings.cf_access_aud):
        from .access import AccessMiddleware, AccessVerifier

        app.add_middleware(
            AccessMiddleware,
            verifier=access_verifier or AccessVerifier(settings.cf_access_team_domain, settings.cf_access_aud),
            allowed_emails={e.strip() for e in settings.allowed_emails.split(",") if e.strip()},
        )
    else:
        log.warning("CF_ACCESS_TEAM_DOMAIN / CF_ACCESS_AUD not set: the app is open to anyone who can reach it")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals["rating_choices"] = library.RATING_CHOICES
    templates.env.filters["stars"] = stars
    templates.env.filters["rating_label"] = rating_label
    templates.env.filters["nice_date"] = nice_date
    templates.env.filters["short_country"] = lambda c: SHORT_COUNTRY.get(c, c)
    templates.env.filters["nice_datetime"] = nice_datetime
    templates.env.globals["asset_v"] = asset_version()

    def make_tmdb(conn):
        if tmdb_factory:
            return tmdb_factory(conn)
        if not settings.has_tmdb:
            return None
        from .tmdb import make_tmdb as mk

        return mk(conn, settings)

    def get_conn() -> Iterator[sqlite3.Connection]:
        conn = connect(settings.db_path, init=False)
        try:
            yield conn
        finally:
            conn.close()

    def render(request: Request, name: str, **ctx) -> HTMLResponse:
        ctx["root"] = request.scope.get("root_path", "")
        return templates.TemplateResponse(request, name, ctx)

    def recs_context(conn: sqlite3.Connection) -> dict:
        payload = recommend.latest_cached(conn)
        return {
            "payload": payload,
            "items": recommend.visible_items(conn, payload),
            "stale": recommend.is_stale(conn, payload),
        }

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, conn: sqlite3.Connection = Depends(get_conn)):
        payload = recommend.latest_cached(conn)
        has_pool = conn.execute("SELECT 1 FROM candidates LIMIT 1").fetchone() is not None
        if has_pool and settings.for_you_llm is None and recommend.is_stale(conn, payload):
            # Without an LLM, regenerating takes about a second, so keep the list current automatically.
            recommend.generate(conn, settings, tmdb=make_tmdb(conn))
        stats = {
            "films": conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0],
            "watchlist": len(library.watchlist(conn)),
        }
        return render(request, "index.html", stats=stats, llm_ready=settings.rerank_provider is not None,
                      **recs_context(conn))

    # Plain `def` endpoints run in FastAPI's threadpool, so a slow LLM call doesn't block the server.
    @app.post("/refresh", response_class=HTMLResponse)
    def refresh(request: Request, conn: sqlite3.Connection = Depends(get_conn)):
        recommend.generate(conn, settings, tmdb=make_tmdb(conn), llm_client=llm_client)
        return render(request, "_recs.html", **recs_context(conn))

    @app.post("/feedback/{tmdb_id}", response_class=HTMLResponse)
    def feedback(
        request: Request,
        tmdb_id: int,
        kind: str = Form(...),
        rating: str = Form(""),
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        """Buttons on recommendation cards."""
        if kind not in FEEDBACK_KINDS:
            raise HTTPException(400, "unknown feedback kind")
        value = _parse_rating(rating)
        if kind == "seen":
            conn.execute("INSERT INTO feedback(tmdb_id, kind) VALUES (?, 'seen')", (tmdb_id,))
            library.set_watched(conn, tmdb_id, value)
        elif kind == "want_to_watch":
            library.set_watchlist(conn, tmdb_id, True)
        else:
            library.set_not_interested(conn, tmdb_id, True)
        movie = get_movie(conn, tmdb_id)
        return render(request, "_feedback_done.html", movie=movie, tmdb_id=tmdb_id, kind=kind, rating=value)

    @app.post("/undo/{tmdb_id}", response_class=HTMLResponse)
    def undo(request: Request, tmdb_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        conn.execute("DELETE FROM feedback WHERE tmdb_id=?", (tmdb_id,))
        conn.execute("DELETE FROM ratings WHERE tmdb_id=? AND source='app'", (tmdb_id,))
        conn.commit()
        return HTMLResponse('<p class="undone">Undone. It can show up in recommendations again.</p>')

    # -- search & film pages ------------------------------------------------------------

    @app.get("/search", response_class=HTMLResponse)
    def search(request: Request, q: str = "", conn: sqlite3.Connection = Depends(get_conn)):
        q = q.strip()
        results, error = [], None
        if q:
            tmdb = make_tmdb(conn)
            if tmdb is None:
                error = "TMDB_API_KEY is not set, so search is unavailable."
            else:
                try:
                    results = tmdb.search_movie(q)[:20]
                except TMDBError as e:
                    error = f"TMDB search failed: {e}"
        for r in results:
            r["year"] = (r.get("release_date") or "")[:4]
        ids = [r["id"] for r in results]
        st = library.statuses(conn, ids)
        known = {m["tmdb_id"]: m for m in load_movies(conn, set(ids)).values() if m.get("detailed") and m.get("countries") is not None}
        template = "_search_results.html" if request.headers.get("HX-Request") else "search.html"
        return render(request, template, q=q, results=results, statuses=st, known=known, error=error)

    @app.get("/film/{tmdb_id}/meta", response_class=HTMLResponse)
    def film_meta(request: Request, tmdb_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        """Director and country for a search result (loaded lazily, one small request per row)."""
        ensure_movie(conn, make_tmdb(conn), tmdb_id)
        return render(request, "_meta.html", m=get_movie(conn, tmdb_id))

    @app.get("/ask", response_class=HTMLResponse)
    def ask_page(request: Request, q: str = "", conn: sqlite3.Connection = Depends(get_conn)):
        """Recommendations from a prompt like "a nouvelle vague film" (needs an LLM)."""
        q = q.strip()
        result, items, error = None, [], None
        if q:
            tmdb = make_tmdb(conn)
            if settings.rerank_provider is None:
                error = "No AI model is configured: set GEMINI_API_KEY (free) or ANTHROPIC_API_KEY."
            elif tmdb is None:
                error = "TMDB_API_KEY is not set."
            else:
                result = ask_mod.ask(conn, settings, q, tmdb=tmdb, client=llm_client)
                watched = set(load_ratings(conn))
                items = [it for it in result["items"] if it["tmdb_id"] not in watched]
                error = result["error"]
        st = library.statuses(conn, [it["tmdb_id"] for it in items])
        template = "_ask_results.html" if request.headers.get("HX-Request") else "ask.html"
        return render(request, template, q=q, result=result, items=items, statuses=st, error=error,
                      llm_ready=settings.rerank_provider is not None)

    @app.get("/about", response_class=HTMLResponse)
    def about(request: Request):
        return render(request, "about.html")

    @app.get("/film/{tmdb_id}", response_class=HTMLResponse)
    def film(request: Request, tmdb_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        if not ensure_movie(conn, make_tmdb(conn), tmdb_id):
            raise HTTPException(404, "film not found")
        return render(request, "film.html", m=get_movie(conn, tmdb_id), s=library.status(conn, tmdb_id))

    @app.post("/film/{tmdb_id}/{action}", response_class=HTMLResponse)
    def film_action(
        request: Request,
        tmdb_id: int,
        action: str,
        rating: str = Form(""),
        watched_date: str = Form(""),
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        """Diary actions; each returns the refreshed rating box."""
        if action not in FILM_ACTIONS:
            raise HTTPException(404)
        if not ensure_movie(conn, make_tmdb(conn), tmdb_id):
            raise HTTPException(404, "film not found")
        if action == "rate":
            value = _parse_rating(rating)
            if value is None:
                raise HTTPException(400, "rating required")
            library.set_watched(conn, tmdb_id, value)
        elif action == "watched":
            library.set_watched(conn, tmdb_id, None, keep_rating=True)
        elif action == "unrate":
            library.clear_rating(conn, tmdb_id)
        elif action == "unwatch":
            library.unwatch(conn, tmdb_id)
        elif action == "date":
            try:
                date.fromisoformat(watched_date)
            except ValueError:
                raise HTTPException(400, "date must be YYYY-MM-DD")
            library.set_watched_date(conn, tmdb_id, watched_date)
        elif action in ("watchlist-add", "watchlist-remove"):
            library.set_watchlist(conn, tmdb_id, action == "watchlist-add")
        elif action in ("not-interested", "interested"):
            library.set_not_interested(conn, tmdb_id, action == "not-interested")
        return render(request, "_rate.html", s=library.status(conn, tmdb_id), compact=request.query_params.get("compact"))

    @app.get("/films", response_class=HTMLResponse)
    def films(request: Request, sort: str = "recent", conn: sqlite3.Connection = Depends(get_conn)):
        rows = library.my_films(conn, sort)
        summary = {"count": len(rows), "rated": sum(1 for r in rows if r["my_rating"] is not None)}
        return render(request, "films.html", films=rows, sort=sort, sorts=list(library.SORTS), summary=summary)

    @app.get("/watchlist", response_class=HTMLResponse)
    def watchlist(request: Request, conn: sqlite3.Connection = Depends(get_conn)):
        movies = library.watchlist(conn)
        return render(request, "watchlist.html", movies=movies, statuses=library.statuses(conn, [m["tmdb_id"] for m in movies]))

    @app.get("/healthz", response_class=PlainTextResponse)
    def healthz(conn: sqlite3.Connection = Depends(get_conn)):
        conn.execute("SELECT 1")
        return "ok"

    return app


def app_factory() -> FastAPI:
    """For `uvicorn --factory snob.web:app_factory`."""
    return create_app()
