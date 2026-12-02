# How snob works

This page is for changing the code. It covers how the pieces fit together, why they're built the
way they are, and where to look. For using and deploying the app, see the [README](../README.md).

## Code map

| file | responsibility |
|---|---|
| `snob/web.py` | FastAPI app: pages, HTMX partials, diary actions, Ask, `/healthz` |
| `snob/access.py` | Cloudflare Access JWT check (middleware) |
| `snob/library.py` | the diary: watched / rated / watchlist / not interested, My films, watchlist queries |
| `snob/scoring.py` | hybrid candidate scoring (`Weights`, `score_candidates`) |
| `snob/recommend.py` | "For you": score → variety cap → optional AI rerank → cache |
| `snob/rerank.py` | AI rerank prompt, response validation, scoring-order fallback |
| `snob/ask.py` | prompt → AI plan → TMDB → ranked by taste |
| `snob/llm.py` | one `complete_json()` for Claude, OpenRouter, Gemini and Ollama |
| `snob/tmdb.py` | TMDB client: throttled, retried, thread-safe, cached in SQLite |
| `snob/enrich.py` | film details into `movies`, the candidate pool, the refresh policy |
| `snob/embed.py` | plot embeddings into `movie_vectors` (lazy-loads sentence-transformers) |
| `snob/letterboxd_csv.py`, `snob/rss.py` | Letterboxd import and diary sync |
| `snob/evaluate.py` | offline recall@K |
| `snob/db.py` | schema, migrations, connection (loads sqlite-vec) |
| `snob/config.py` | settings from environment variables / `.env` |
| `snob/cli.py` | the `snob` command |
| `Dockerfile`, `start_docker.sh`, `backup.sh`, `jobs.sh` | deployment (see the README) |

The web process never imports torch. Only `snob embed` (run by the scheduled jobs) loads the
embedding model, so the web service stays small on the Pi.

## Data model

One SQLite file (`data/snob.db` in development, `/app/data/snob.db` in the container).

| table | contents |
|---|---|
| `movies` | TMDB films: title, year, overview, genres, director, cast, keywords, countries, votes, poster. `detailed = 1` once the full details have been fetched. |
| `movie_vectors` | `sqlite-vec` `vec0` table: 384-dimension plot embeddings, cosine distance |
| `ratings` | your diary: one row per watched film (`rating` is NULL for watched-but-unrated), watched date, source (`csv`, `rss`, `app`) |
| `feedback` | `want_to_watch`, `not_interested`, `seen` (from "For you" cards) |
| `candidates` | candidate pool membership: source (`top_rated`, `popular`, `tmdb_rec`) and, for `tmdb_rec`, the liked film that produced it |
| `letterboxd_map`, `unmatched`, `rss_seen` | Letterboxd import and sync bookkeeping |
| `recommendation_cache`, `ask_cache` | cached "For you" lists and Ask answers |
| `tmdb_cache` | cached TMDB list and search responses |
| `meta` | `data_version` |

**`data_version`** is bumped by database triggers on every change to `ratings` or `feedback`.
Cached "For you" lists store the version they were built from, which is how the app knows a list
is stale. Without AI ranking, opening "For you" rebuilds a stale list on the spot (about a
second).

**Migrations** run in `db.connect()`: tables are created if missing, and `_migrate()` adds
columns introduced later (e.g. `movies.countries`).

**The diary always wins**: ratings set in the app are written with source `app` and override
imported ones. CSV imports never overwrite RSS or app rows, and a newer RSS entry for a film
(e.g. a rewatch) updates it.

## "For you"

1. **Scoring** ([scoring.py](../snob/scoring.py)) scores every candidate you haven't rated or
   dismissed:

   | component | what it does |
   |---|---|
   | similarity | For each film you rated ≥ 4★, its 50 nearest plot neighbours in `movie_vectors`. A candidate gets credit from its 3 strongest links, weighted by your rating (4★ → 1, 5★ → 2). Per-favourite neighbours instead of one averaged "taste vector", so mixed tastes don't blur together. |
   | director | sharing a director with a liked film (weight 1.0) |
   | cast | shared top-billed actors (0.2 each, up to 3) |
   | genre | your smoothed per-genre rating affinity |
   | tmdb_rec | TMDB lists it among the recommendations for a liked film |
   | quality | small boost from TMDB's average rating (only with ≥ 300 votes) |
   | dislike | penalty for being a plot neighbour of a film rated ≤ 2★ or marked "not interested" |

   Weights live in `Weights` and can be overridden with `SNOB_WEIGHTS` (JSON) without code
   changes. The director weight was tuned with the evaluation (below): raising it from 0.35 to 1.0
   took recall@50 from 0.06 to 0.46, since favourites cluster heavily by director.

2. **Variety cap** ([recommend.py](../snob/recommend.py) `diversify`): at most 2 films per director
   in the 30-film shortlist, so a few favourite directors don't fill the whole list
   (`max_per_director`). The evaluation ignores the cap, because it measures ranking, not presentation.

3. **AI rerank** ([rerank.py](../snob/rerank.py)), only if enabled (see the README). The 30-film
   shortlist and a summary of your ratings (favourites, dislikes, their directors and genres) go to
   the model, which returns `{picks: [{tmdb_id, reason}]}`. Unknown or duplicate ids are dropped,
   and if fewer than 10 valid picks come back, the list is topped up from the scoring order.
   Without AI, the top 10 come straight from scoring, with the scorer's own reasons.

4. The result is stored in `recommendation_cache`, along with streaming providers for your region
   (`SNOB_REGION`, default GB). Films you've acted on since are hidden from the cached list.

## Ask

[ask.py](../snob/ask.py) turns a prompt into recommendations. A plain embedding search doesn't
work for this: plot embeddings capture what a film is about, not film history ("nouvelle vague",
"whodunnit"). Instead:

1. **Plan.** The AI returns up to 15 specific films (title, year, a reason under 15 words) and TMDB
   `/discover` filters: genres, keywords, countries, language, years, minimum rating and votes.
   You've already watched these films, so it skips them (the prompt includes their titles).
2. **Resolve named films.** First against the local `movies` table, then TMDB search for the rest,
   8 requests at a time. The title must match (title or original title) and the year be within 2.
   A same-year film with a different title is never accepted, because the model's reason would
   then appear on the wrong film.
3. **Discover** with the filters (2 pages), retrying without keywords if nothing comes back.
4. **Details** for up to 40 candidates, fetched in parallel; database writes stay on one thread.
5. **Rank**: `1.5 × relevance + taste score`. Relevance is highest for films the model named early,
   and for those found both by name and by the filters. The taste score is the same scorer as
   "For you". Top 12 are shown.
6. Successful answers are cached in `ask_cache` for 24 hours, keyed by provider, model and the
   normalised prompt. Failures aren't cached, so they can simply be retried.

`snob ask` prints how long the model and the TMDB part took. Nearly all of the time is the
model writing its plan; with your database, the TMDB part is under a second.

## AI providers

[llm.py](../snob/llm.py) has one function, `complete_json(provider, model, system, prompt,
schema)`, so the rest of the app doesn't care which provider is configured. Each provider asks
for strict JSON against the same schema.

| provider | API | fallback and failure handling |
|---|---|---|
| Claude | Anthropic SDK, `output_config.format` | server-side refusal fallback for models that support it |
| OpenRouter | OpenAI-compatible chat, `response_format: json_schema` | OpenRouter tries the `models` list on errors. A cut-off answer (reasoning models can use up `max_tokens`) is retried from the next model by the app. Reasoning effort is set low. |
| Gemini | REST `generateContent`, `responseSchema` | an overloaded model is retried once; a slow one is skipped; give up after 60 s overall |
| Ollama | local `/api/chat`, `format` | larger context window (the default would silently cut the prompt) |

Errors worth showing (quota, overload, bad key, privacy settings) become `LLMError` with a plain
message, which the pages display. API keys go in headers, never in URLs.

`Settings.rerank_provider` picks the provider (the first key found under `auto`).
`Settings.for_you_llm` decides whether "For you" uses it.

## TMDB data and caching

[tmdb.py](../snob/tmdb.py) throttles to about 33 requests per second (TMDB allows ~50) and retries
429 and 5xx responses. It's safe to share between threads: the rate limit and the SQLite cache
are behind a lock, while the requests themselves run concurrently.

TMDB requests come almost entirely from the weekly job (`snob weekly`, Friday mornings in the
suggested crontab). The nightly job only fetches what something new needs: details for films that
have none, and TMDB's recommendations for a film you've just rated 4★ or higher. On a night when
nothing changed, it makes no TMDB requests.

| data | kept in | refreshed |
|---|---|---|
| film details | `movies` | every 90 days for films from the last 2 years or not yet released (they're still being filled in on TMDB), every 3 years for older films. Votes, popularity and posters update for free whenever a film appears in a list page. |
| popular list (10 pages) | `tmdb_cache` | 6 days: every weekly run |
| top-rated list (250 pages) | `tmdb_cache` | 85 days: about quarterly |
| "recommended alongside" lists | `tmdb_cache` | when a film first becomes a favourite, then every 180 days |
| title and keyword searches | `tmdb_cache` | 30 days |
| discover results | `tmdb_cache` | 7 days |
| streaming providers | `tmdb_cache` | 7 days |
| genre list | `tmdb_cache` | 365 days |

**Lifetimes and the weekly job.** The list lifetimes are just under a whole number of weeks. With a
7-day lifetime, a page fetched last Friday at 04:00:30 would still be valid this Friday at 04:00:00
and would wait another week.

**Jitter.** Each `tmdb_cache` entry stores an `expires_at` of 80–100% of its lifetime, chosen when
it's stored. Pages fetched in the same run therefore expire over several weeks rather than all
together, e.g. the 250 top-rated pages spread over about three Fridays. The jitter only ever
shortens a lifetime, so a 6-day entry still expires before the next weekly run. The lifetime passed
in code also caps `expires_at`, so lowering one takes effect straight away.

**Pruning.** Each `candidates` row has a `last_seen` date, updated whenever a list (from TMDB or
the cache) returns that film. Rows not seen for 60 days are deleted at the end of `build-pool`, so
films that were popular once don't stay in the pool, and keep being refreshed, for good.
Favourites' recommendations are re-read from the cache every week, so they stay as long as the
film is a favourite. Rated, watchlisted and dismissed films keep their details either way.

`enrich` fetches everything that has no details yet, plus up to 500 films that are due for a
refresh, longest-waiting first. When a film's overview changes, its embedding is dropped and
recomputed by the next `embed`.

## Evaluation

`snob evaluate` hides a random 15% of your 4.5–5★ films, scores everything with the rest, and
measures how many hidden films land in the top 50 (recall@50), over several seeded trials. It
also reports pool coverage: how many hidden films the candidate pool contains at all, which caps
what any scoring change can achieve.

It measures scoring only: the AI rerank sees just the top 30, so it can't change recall@50.
Use `--trials 30` for stable numbers with a small diary. Try weights without code changes:
`snob evaluate --trials 30 --weights '{"director": 1.5, "cast": 0.3}'`.

## Access and deployment

- **Access check:** [access.py](../snob/access.py) verifies the Cloudflare Access JWT (signature from
  the team's published keys, the application's audience, the issuer, expiry). It accepts the token
  from the `Cf-Access-Jwt-Assertion` header or the `CF_Authorization` cookie. `SNOB_ALLOWED_EMAILS`
  can narrow access further. `/healthz` is the only open path.
- **Image layers:** the Dockerfile installs dependencies (read from `pyproject.toml`) in their own
  layer, so code changes rebuild in seconds.
- **Backups:** `backup.sh` uses `VACUUM INTO` inside the container for a consistent copy. This
  works without the sqlite-vec extension: `vec0`'s data lives in ordinary tables underneath.
- **`put`:** `backup.sh put` deletes the old `-wal` and `-shm` files when swapping a database in.
  They belong to the previous file and would corrupt the new one.
