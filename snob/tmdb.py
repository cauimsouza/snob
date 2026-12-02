"""Small TMDB v3 client: throttled, retries on 429/5xx, caches list/search responses in SQLite.

Movie details are not cached raw (too big); they are parsed into the `movies` table,
which acts as their cache (see enrich.py).
"""

from __future__ import annotations

import json
import logging
import random
import sqlite3
import threading
import time

import httpx

log = logging.getLogger(__name__)

BASE_URL = "https://api.themoviedb.org/3"
DAY = 86400
# Each cached response expires after 80-100% of its ttl, chosen when it's stored, so pages fetched on
# the same night don't all expire on the same night. The jitter only ever shortens the ttl: a 6-day
# entry still expires before the next weekly run.
TTL_JITTER = 0.2


class TMDBError(RuntimeError):
    pass


class TMDB:
    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        api_key: str | None = None,
        read_token: str | None = None,
        *,
        client: httpx.Client | None = None,
        min_interval: float = 0.03,  # ~33 req/s, under TMDB's limit (~50/s)
        max_retries: int = 5,
    ):
        if not (api_key or read_token or client):
            raise TMDBError("Set TMDB_API_KEY or TMDB_READ_TOKEN")
        headers = {"Accept": "application/json"}
        if read_token:
            headers["Authorization"] = f"Bearer {read_token}"
        self._params = {"api_key": api_key} if (api_key and not read_token) else {}
        self.http = client or httpx.Client(base_url=BASE_URL, headers=headers, timeout=20)
        self.conn = conn
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last = 0.0
        # Safe to share between threads: the rate limit and the SQLite cache are guarded by this lock,
        # while the HTTP requests themselves run concurrently.
        self._lock = threading.Lock()
        self.requests_made = 0

    # -- low level -----------------------------------------------------------------

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last + self.min_interval)
            self._last = slot
        if slot > now:
            time.sleep(slot - now)

    def get(self, path: str, params: dict | None = None, *, ttl: float | None = None) -> dict:
        """GET a TMDB endpoint. With `ttl` (seconds), responses are cached in SQLite (see TTL_JITTER)."""
        params = {k: v for k, v in (params or {}).items() if v is not None}
        key = path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        if ttl is not None and self.conn is not None:
            with self._lock:
                row = self.conn.execute(
                    "SELECT payload, fetched_at, expires_at FROM tmdb_cache WHERE key=?", (key,)
                ).fetchone()
            # The ttl passed now still caps the stored expiry, so shortening a ttl in code takes effect.
            if row and time.time() < min(row["fetched_at"] + ttl, row["expires_at"] or float("inf")):
                return json.loads(row["payload"])

        data = self._request(path, params)

        if ttl is not None and self.conn is not None:
            now = time.time()
            expires_at = now + ttl * random.uniform(1 - TTL_JITTER, 1)
            with self._lock:
                self.conn.execute(
                    "INSERT OR REPLACE INTO tmdb_cache(key, payload, fetched_at, expires_at) VALUES (?, ?, ?, ?)",
                    (key, json.dumps(data), now, expires_at),
                )
                self.conn.commit()
        return data

    def _request(self, path: str, params: dict) -> dict:
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.requests_made += 1
            try:
                resp = self.http.get(path, params={**self._params, **params})
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise TMDBError(f"{path}: {e}") from e
                time.sleep(2**attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    break
                delay = float(resp.headers.get("Retry-After", 2**attempt))
                log.warning("TMDB %s on %s; retrying in %.0fs", resp.status_code, path, delay)
                time.sleep(delay)
                continue
            if resp.status_code == 404:
                raise TMDBError(f"{path}: not found")
            if resp.status_code >= 400:
                raise TMDBError(f"{path}: HTTP {resp.status_code} {resp.text[:200]}")
            return resp.json()
        raise TMDBError(f"{path}: gave up after {self.max_retries} retries")

    # -- endpoints -----------------------------------------------------------------

    def search_movie(self, query: str, *, primary_release_year: int | None = None, year: int | None = None) -> list[dict]:
        data = self.get(
            "/search/movie",
            {"query": query, "primary_release_year": primary_release_year, "year": year, "include_adult": "false"},
            ttl=30 * DAY,
        )
        return data.get("results", [])

    def movie(self, tmdb_id: int) -> dict:
        return self.get(f"/movie/{tmdb_id}", {"append_to_response": "credits,keywords"})

    def recommendations(self, tmdb_id: int, page: int = 1) -> dict:
        # Fetched once when a film becomes a favourite, then refreshed about twice a year.
        return self.get(f"/movie/{tmdb_id}/recommendations", {"page": page}, ttl=180 * DAY)

    # The list ttls assume the weekly job: just under a whole number of weeks, so an entry fetched last
    # Friday has expired by this Friday's run.
    def top_rated(self, page: int = 1) -> dict:
        return self.get("/movie/top_rated", {"page": page}, ttl=85 * DAY)  # moves slowly: about quarterly

    def popular(self, page: int = 1) -> dict:
        return self.get("/movie/popular", {"page": page}, ttl=6 * DAY)  # every weekly run

    def search_keyword(self, query: str) -> list[dict]:
        return self.get("/search/keyword", {"query": query}, ttl=30 * DAY).get("results", [])

    def discover(self, params: dict, page: int = 1) -> dict:
        return self.get("/discover/movie", {**params, "page": page, "include_adult": "false"}, ttl=7 * DAY)

    def genres(self) -> dict[int, str]:
        data = self.get("/genre/movie/list", ttl=365 * DAY)  # practically never changes
        return {g["id"]: g["name"] for g in data.get("genres", [])}

    def watch_providers(self, tmdb_id: int, region: str) -> dict:
        data = self.get(f"/movie/{tmdb_id}/watch/providers", ttl=7 * DAY)
        return data.get("results", {}).get(region, {})


def make_tmdb(conn: sqlite3.Connection, settings) -> TMDB:
    return TMDB(conn, api_key=settings.tmdb_api_key, read_token=settings.tmdb_read_token)
