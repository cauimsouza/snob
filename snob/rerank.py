"""LLM rerank: top-30 scored candidates -> best 10 with a one-line reason each.

The model's answer is validated: only ids from the candidate list are kept (deduplicated),
and if anything goes wrong we fall back to the scoring order with algorithmic reasons.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .llm import LLMError, complete_json
from .scoring import Scored

log = logging.getLogger(__name__)

PICK_COUNT = 10


SYSTEM_PROMPT = """You are a film recommender for one person. You are given a summary of their \
Letterboxd ratings (0.5-5 stars) and a shortlist of unseen candidate films, each with the signals \
that put it on the shortlist. Choose the films this person is most likely to love.

Favour films that fit the specific things they rate highly rather than generally acclaimed films, \
keep some variety in the final list rather than ten films of one kind, and treat "Caution" signals \
as a reason to rank a film lower. For each pick, write one sentence (under 30 words) addressed to \
them ("you") explaining why it suits their taste, referring to films they rated where it helps. \
Only choose ids from the candidate list."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"tmdb_id": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["tmdb_id", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["picks"],
    "additionalProperties": False,
}


@dataclass
class Pick:
    tmdb_id: int
    reason: str
    by_llm: bool


def _short(text: str | None, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def taste_summary(ratings: dict[int, float | None], movies: dict[int, dict], *, n_fav: int = 40, n_dis: int = 15) -> str:
    rated = [(r, i) for i, r in ratings.items() if r is not None and i in movies]
    if not rated:
        return "No ratings yet."

    def line(r: float, i: int) -> str:
        m = movies[i]
        extra = ", ".join(x for x in [m.get("director"), "/".join(m.get("genres", [])[:3])] if x)
        return f"- {m['title']} ({m.get('year') or '?'}) ★{r:g}" + (f" — {extra}" if extra else "")

    rated.sort(key=lambda x: (-x[0], -(movies[x[1]].get("vote_count") or 0)))
    favs = [x for x in rated if x[0] >= 4][:n_fav]
    dis = sorted([x for x in rated if x[0] <= 2.5])[:n_dis]
    avg = sum(r for r, _ in rated) / len(rated)
    out = [f"{len(rated)} rated films, average ★{avg:.2f}.", "", "Favourites:"]
    out += [line(r, i) for r, i in favs] or ["- (none)"]
    out += ["", "Disliked:"] + ([line(r, i) for r, i in dis] or ["- (none)"])
    return "\n".join(out)


def candidate_block(scored: list[Scored], movies: dict[int, dict], overview_chars: int = 300) -> str:
    out = []
    for s in scored:
        m = movies[s.tmdb_id]
        head = f"[{s.tmdb_id}] {m['title']} ({m.get('year') or '?'})"
        meta = "; ".join(
            x
            for x in [
                f"dir. {m['director']}" if m.get("director") else "",
                "/".join(m.get("genres", [])[:3]),
                f"TMDB {m['vote_average']:.1f}" if m.get("vote_average") else "",
            ]
            if x
        )
        out.append(
            f"{head} — {meta}\n  Plot: {_short(m.get('overview'), overview_chars)}\n"
            f"  Signals: {'; '.join(s.reasons[:3]) or 'general fit'}"
        )
    return "\n".join(out)


def validate_picks(raw: object, allowed: set[int], limit: int = PICK_COUNT) -> list[Pick]:
    """Keep only well-formed picks whose id is in the candidate list; drop duplicates."""
    if isinstance(raw, dict):
        raw = raw.get("picks")
    if not isinstance(raw, list):
        return []
    picks: list[Pick] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            tid = int(item.get("tmdb_id"))
        except (TypeError, ValueError):
            continue
        reason = item.get("reason")
        if tid not in allowed or tid in seen or not isinstance(reason, str) or not reason.strip():
            continue
        seen.add(tid)
        picks.append(Pick(tid, reason.strip(), True))
        if len(picks) == limit:
            break
    return picks


def fallback_picks(scored: list[Scored], exclude: set[int], n: int) -> list[Pick]:
    out = []
    for s in scored:
        if len(out) == n:
            break
        if s.tmdb_id in exclude:
            continue
        reason = s.reasons[0] if s.reasons else "Strong overall match with your ratings"
        out.append(Pick(s.tmdb_id, reason + ".", False))
    return out


def build_prompt(scored: list[Scored], ratings: dict[int, float | None], movies: dict[int, dict], overview_chars: int) -> str:
    return (
        "<my_ratings>\n" + taste_summary(ratings, movies) + "\n</my_ratings>\n\n"
        f"<candidates count=\"{len(scored)}\">\n" + candidate_block(scored, movies, overview_chars) + "\n</candidates>\n\n"
        f"Pick the best {PICK_COUNT} for me, best first."
    )


def llm_rerank(
    scored: list[Scored],
    ratings: dict[int, float | None],
    movies: dict[int, dict],
    *,
    model: str,
    provider: str = "anthropic",
    effort: str = "low",
    ollama_host: str = "http://localhost:11434",
    api_key: str | None = None,
    client=None,
    meta: dict | None = None,
) -> tuple[list[Pick], str | None]:
    """Returns (picks, error). picks always has up to PICK_COUNT items (topped up from scoring order)."""
    allowed = {s.tmdb_id for s in scored}
    error = None
    picks: list[Pick] = []
    try:
        # Shorter plots for small local models: they read slowly and lose focus in long prompts.
        overview_chars = 200 if provider == "ollama" else 300
        raw = complete_json(
            provider, model, SYSTEM_PROMPT, build_prompt(scored, ratings, movies, overview_chars), RESPONSE_SCHEMA,
            effort=effort, api_key=api_key, ollama_host=ollama_host, client=client, meta=meta,
        )
        picks = validate_picks(raw, allowed)
        if not picks:
            error = "no valid picks in model response"
    except Exception as e:  # network, auth, JSON… the page must still render
        log.warning("LLM rerank failed: %s", e)
        error = str(e) if isinstance(e, LLMError) else f"{type(e).__name__}: {e}"
    if len(picks) < PICK_COUNT:
        picks += fallback_picks(scored, {p.tmdb_id for p in picks}, PICK_COUNT - len(picks))
    return picks, error
