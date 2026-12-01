"""Hybrid candidate scoring.

score = similarity    (plot-embedding neighbours of each liked film, weighted by my rating;
                       per-favourite KNN, *not* one averaged taste vector)
      + director      (shares a director with a liked film)
      + cast          (shares top-billed cast with liked films)
      + genre         (my genre affinity, from all ratings)
      + tmdb_rec      (TMDB /recommendations of liked films)
      + quality       (TMDB vote average, only with enough votes)
      - dislike       (plot-neighbour of films I rated <= 2 or marked "not interested")
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields

from .db import feedback_ids, movie_row_to_dict


@dataclass
class Weights:
    like_threshold: float = 4.0
    dislike_threshold: float = 2.0
    neighbours: int = 50          # K nearest neighbours per liked film
    sim_floor: float = 0.25       # cosine similarity below this counts as unrelated
    sim_top_n: int = 3            # sum the strongest N liked-film contributions
    similarity: float = 1.0
    director: float = 1.0         # tuned on recall@50 (2026-12): 0.35 -> 1.0 took recall from 0.06 to 0.46
    cast: float = 0.2             # per shared actor
    max_per_director: int = 2     # variety cap when building the shortlist (not used by `evaluate`)
    cast_cap: int = 3
    genre: float = 0.3
    tmdb_rec: float = 0.12        # per liked film that TMDB-recommends the candidate
    tmdb_rec_cap: int = 4
    quality: float = 0.25
    quality_min_votes: int = 300
    dislike: float = 0.8
    not_interested: float = 0.5   # weight of "not interested" relative to a 1-star-below-neutral rating

    @classmethod
    def from_json(cls, s: str | None) -> "Weights":
        w = cls()
        if s:
            known = {f.name for f in fields(cls)}
            for k, v in json.loads(s).items():
                if k not in known:
                    raise ValueError(f"unknown weight {k!r}; known: {sorted(known)}")
                setattr(w, k, type(getattr(w, k))(v))
        return w

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Scored:
    tmdb_id: int
    score: float
    components: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


class NeighbourIndex:
    """KNN over the sqlite-vec table, memoised per seed (results don't depend on ratings)."""

    def __init__(self, conn: sqlite3.Connection, k_fetch: int = 300):
        self.conn = conn
        self.k_fetch = k_fetch
        self._cache: dict[int, list[tuple[int, float]]] = {}

    def neighbours(self, tmdb_id: int) -> list[tuple[int, float]]:
        """[(neighbour_id, cosine_similarity)], most similar first, excluding the film itself."""
        if tmdb_id not in self._cache:
            row = self.conn.execute("SELECT embedding FROM movie_vectors WHERE tmdb_id=?", (tmdb_id,)).fetchone()
            if row is None:
                self._cache[tmdb_id] = []
            else:
                rows = self.conn.execute(
                    "SELECT tmdb_id, distance FROM movie_vectors WHERE embedding MATCH ? AND k = ?",
                    (row[0], self.k_fetch),
                ).fetchall()
                self._cache[tmdb_id] = [(r[0], 1.0 - r[1]) for r in rows if r[0] != tmdb_id]
        return self._cache[tmdb_id]


def _stars(r: float) -> str:
    return f"★{r:g}"


def load_movies(conn: sqlite3.Connection, ids: set[int]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    ids_list = list(ids)
    for i in range(0, len(ids_list), 900):
        chunk = ids_list[i : i + 900]
        for row in conn.execute(f"SELECT * FROM movies WHERE tmdb_id IN ({','.join('?' * len(chunk))})", chunk):
            out[row["tmdb_id"]] = movie_row_to_dict(row)
    return out


def candidate_universe(conn: sqlite3.Connection) -> set[int]:
    return {r[0] for r in conn.execute("SELECT DISTINCT tmdb_id FROM candidates")}


def score_candidates(
    conn: sqlite3.Connection,
    ratings: dict[int, float | None],
    *,
    weights: Weights | None = None,
    universe: set[int] | None = None,
    excluded: set[int] | None = None,
    index: NeighbourIndex | None = None,
) -> list[Scored]:
    """Score every film in `universe` (default: the candidate pool) that I haven't rated or dismissed.

    `ratings` is passed in (rather than read here) so the offline evaluation can hide some of them.
    """
    w = weights or Weights()
    index = index or NeighbourIndex(conn, k_fetch=min(max(w.neighbours * 4, 200), 1000))
    if universe is None:
        universe = candidate_universe(conn)
    if excluded is None:
        excluded = feedback_ids(conn)
    excluded = set(excluded) | set(ratings)
    pool = {i for i in universe if i not in excluded}

    rated = {i: r for i, r in ratings.items() if r is not None}
    not_interested = feedback_ids(conn, "not_interested")
    movies = load_movies(conn, pool | set(rated) | not_interested)
    pool &= set(movies)

    liked = {i: r - 3.0 for i, r in rated.items() if r >= w.like_threshold}           # 4 -> 1, 5 -> 2
    disliked = {i: 3.0 - r for i, r in rated.items() if r <= w.dislike_threshold}     # 2 -> 1, 0.5 -> 2.5
    for i in not_interested:
        disliked.setdefault(i, w.not_interested)

    def title(i: int) -> str:
        m = movies.get(i)
        return f"{m['title']} ({m['year']})" if m and m.get("year") else (m["title"] if m else str(i))

    # -- similarity to liked films (per-favourite KNN) ------------------------------------
    sim_contrib: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for seed, wt in liked.items():
        taken = 0
        for nid, sim in index.neighbours(seed):
            if taken >= w.neighbours:
                break
            if nid not in pool:
                continue
            taken += 1
            if sim > w.sim_floor:
                sim_contrib[nid].append((wt * (sim - w.sim_floor), seed))

    dislike_contrib: dict[int, tuple[float, int]] = {}
    for seed, wt in disliked.items():
        taken = 0
        for nid, sim in index.neighbours(seed):
            if taken >= w.neighbours:
                break
            if nid not in pool:
                continue
            taken += 1
            c = wt * (sim - w.sim_floor)
            if c > 0 and c > dislike_contrib.get(nid, (0, 0))[0]:
                dislike_contrib[nid] = (c, seed)

    # -- people ---------------------------------------------------------------------------
    director_of: dict[str, tuple[float, int]] = {}
    actor_of: dict[str, tuple[float, int]] = {}
    for seed, wt in liked.items():
        m = movies.get(seed)
        if not m:
            continue
        for d in (m.get("director") or "").split(", "):
            if d and wt > director_of.get(d, (0, 0))[0]:
                director_of[d] = (wt, seed)
        for a in m.get("cast", [])[:5]:
            if wt > actor_of.get(a, (0, 0))[0]:
                actor_of[a] = (wt, seed)

    # -- genre affinity (smoothed mean of centred ratings) --------------------------------
    mean_rating = sum(rated.values()) / len(rated) if rated else 3.0
    g_sum: dict[str, float] = defaultdict(float)
    g_cnt: dict[str, int] = defaultdict(int)
    for i, r in rated.items():
        for g in movies.get(i, {}).get("genres", []):
            g_sum[g] += r - mean_rating
            g_cnt[g] += 1
    affinity = {g: g_sum[g] / (g_cnt[g] + 5) for g in g_sum}

    # -- TMDB recommendations seeded by liked films ---------------------------------------
    rec_seeds: dict[int, list[int]] = defaultdict(list)
    for cid, seed in conn.execute("SELECT tmdb_id, seed_id FROM candidates WHERE source='tmdb_rec'"):
        if seed in liked and cid in pool:
            rec_seeds[cid].append(seed)

    # -- combine --------------------------------------------------------------------------
    results: list[Scored] = []
    for cid in pool:
        m = movies[cid]
        comp: dict[str, float] = {}
        reasons: list[tuple[float, str]] = []

        contribs = sorted(sim_contrib.get(cid, []), reverse=True)[: w.sim_top_n]
        if contribs:
            comp["similarity"] = w.similarity * sum(c for c, _ in contribs)
            names = ", ".join(f"{title(s)} {_stars(rated[s])}" for _, s in contribs)
            reasons.append((comp["similarity"], f"Plot similar to {names}"))

        dirs = [director_of[d] for d in (m.get("director") or "").split(", ") if d in director_of]
        if dirs:
            wt, seed = max(dirs)
            comp["director"] = w.director * wt
            reasons.append((comp["director"], f"Directed by {m['director']} ({title(seed)} {_stars(rated[seed])})"))

        shared = sorted(((actor_of[a][0], a) for a in m.get("cast", [])[:8] if a in actor_of), reverse=True)
        if shared:
            shared = shared[: w.cast_cap]
            comp["cast"] = w.cast * sum(wt for wt, _ in shared)
            reasons.append((comp["cast"], "Features " + ", ".join(a for _, a in shared)))

        gs = [affinity[g] for g in m.get("genres", []) if g in affinity]
        if gs:
            comp["genre"] = w.genre * sum(gs) / len(gs)

        seeds = rec_seeds.get(cid)
        if seeds:
            top = sorted(seeds, key=lambda s: -liked[s])[: w.tmdb_rec_cap]
            comp["tmdb_rec"] = w.tmdb_rec * sum(liked[s] for s in top)
            reasons.append((comp["tmdb_rec"], "TMDB pairs it with " + ", ".join(title(s) for s in top[:2])))

        if (m.get("vote_count") or 0) >= w.quality_min_votes and m.get("vote_average"):
            q = max(-1.0, min(1.0, (m["vote_average"] - 6.5) / 1.5))
            comp["quality"] = w.quality * q
            if q > 0.6:
                reasons.append((comp["quality"], f"Well rated on TMDB ({m['vote_average']:.1f}, {m['vote_count']:,} votes)"))

        if cid in dislike_contrib:
            c, seed = dislike_contrib[cid]
            comp["dislike"] = -w.dislike * c
            why = f"{_stars(rated[seed])}" if seed in rated else "not interested"
            reasons.append((-comp["dislike"] * 0.5, f"Caution: resembles {title(seed)} ({why})"))

        results.append(
            Scored(
                tmdb_id=cid,
                score=round(sum(comp.values()), 4),
                components={k: round(v, 4) for k, v in comp.items()},
                reasons=[r for _, r in sorted(reasons, key=lambda x: -x[0])],
            )
        )
    results.sort(key=lambda s: (-s.score, s.tmdb_id))
    return results
