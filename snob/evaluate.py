"""Offline evaluation: hide a random slice of my 4.5-5 star films and measure recall@K.

Measures the scoring stage only (the LLM sees just the top 30, so it can't change recall@50).
Hidden films are added to the scoring universe even if they aren't in the candidate pool;
`pool_coverage` reports how many of them the pool would actually have contained.
TMDB-recommendation signals seeded by hidden films are ignored automatically (hidden films
aren't "liked" during the run), so there's no leakage from them.
"""

from __future__ import annotations

import random
import sqlite3
import statistics
from dataclasses import dataclass

from .db import feedback_ids, load_ratings
from .scoring import NeighbourIndex, Weights, candidate_universe, score_candidates


@dataclass
class EvalResult:
    k: int
    trials: int
    held_out_per_trial: int
    recall: float
    recall_stdev: float
    pool_coverage: float
    median_rank: float | None

    def report(self) -> str:
        med = f"{self.median_rank:.0f}" if self.median_rank is not None else "n/a"
        return (
            f"recall@{self.k}: {self.recall:.3f} (±{self.recall_stdev:.3f} over {self.trials} trials, "
            f"{self.held_out_per_trial} hidden films each)\n"
            f"pool coverage: {self.pool_coverage:.1%} of hidden films were in the candidate pool\n"
            f"median rank of hidden films: {med}"
        )


def evaluate(
    conn: sqlite3.Connection,
    *,
    weights: Weights | None = None,
    fraction: float = 0.15,
    k: int = 50,
    trials: int = 5,
    seed: int = 42,
    min_rating: float = 4.5,
) -> EvalResult:
    weights = weights or Weights()
    ratings = load_ratings(conn)
    with_vectors = {r[0] for r in conn.execute("SELECT tmdb_id FROM movie_vectors")}
    favourites = sorted(i for i, r in ratings.items() if r is not None and r >= min_rating and i in with_vectors)
    if len(favourites) < 5:
        raise ValueError(f"need at least 5 embedded films rated >= {min_rating}, have {len(favourites)}")
    n_hide = max(1, round(len(favourites) * fraction))

    pool = candidate_universe(conn)
    excluded = feedback_ids(conn)
    index = NeighbourIndex(conn, k_fetch=min(max(weights.neighbours * 4, 200), 1000))
    rng = random.Random(seed)

    recalls, ranks, covered = [], [], 0
    for _ in range(trials):
        hidden = set(rng.sample(favourites, n_hide))
        visible = {i: r for i, r in ratings.items() if i not in hidden}
        scored = score_candidates(
            conn, visible, weights=weights, universe=pool | hidden, excluded=excluded - hidden, index=index
        )
        position = {s.tmdb_id: n for n, s in enumerate(scored, 1)}
        hits = sum(1 for h in hidden if position.get(h, 10**9) <= k)
        recalls.append(hits / len(hidden))
        ranks += [position.get(h, len(scored) + 1) for h in hidden]
        covered += len(hidden & pool)

    return EvalResult(
        k=k,
        trials=trials,
        held_out_per_trial=n_hide,
        recall=statistics.mean(recalls),
        recall_stdev=statistics.pstdev(recalls),
        pool_coverage=covered / (n_hide * trials),
        median_rank=statistics.median(ranks) if ranks else None,
    )
