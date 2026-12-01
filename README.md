# snob

A self-hosted movie recommender for one person. It learns from your Letterboxd ratings, scores
a pool of ~5–10k TMDB films, has Claude pick and explain the best 10, and learns from the
"seen it / not interested / want to watch" buttons in the web UI.

Python + FastAPI + HTMX, one SQLite file (with `sqlite-vec` for plot embeddings). Built to run
on a Raspberry Pi 5.

```
Letterboxd CSV (once) + RSS (every 3h) ─┐
                                         ├─> match / enrich via TMDB ─> SQLite (movies, ratings, vectors)
TMDB top-rated, popular, /recommendations┘                                │
                                                hybrid scoring (top 30) <─┘
                                                         │
                                        Claude rerank (top 10 + reasons), cached
                                                         │
                                       web UI ── feedback ──> ratings / feedback tables
```

## Setup (Codespaces)

1. Add Codespaces secrets: `TMDB_API_KEY` (or `TMDB_READ_TOKEN`), `ANTHROPIC_API_KEY`, `LETTERBOXD_USER`.
2. Open the codespace. The devcontainer (Python 3.12) creates `.venv` and installs everything, using
   CPU-only torch.
3. `source .venv/bin/activate`

Secrets come only from environment variables or the git-ignored `.env`. Never commit them.

## First run

```bash
# 1. Backfill from the Letterboxd export (Settings → Data → Export, unzip into data/)
snob import-csv --ratings data/letterboxd/ratings.csv --watched data/letterboxd/watched.csv
snob unmatched                      # also written to data/unmatched.csv
snob fuzzy-matches                  # matched on year only; worth a glance
snob match https://boxd.it/xxxx 12345   # fix one by hand (TMDB id from the film's TMDB URL)

# 2. Candidate pool + metadata + embeddings (do this in the codespace; it's faster than the Pi)
snob build-pool                     # ~5k top-rated + ~1k popular + TMDB recs of your 4★+ films
snob enrich                         # credits/keywords for rated + candidate films (~20 req/s)
snob embed                          # all-MiniLM-L6-v2 plot embeddings into sqlite-vec

# 3. Check quality, then generate
snob evaluate                       # recall@50 on hidden 4.5–5★ films
snob recommend                      # prints the 10 picks and caches them
snob serve --host 0.0.0.0           # http://localhost:8000 (port 8000 is forwarded)
```

`snob sync-rss` pulls new diary entries. Your diary must be public, and only films logged
in the diary appear in the feed.

## Using snob as your film diary

You don't need Letterboxd day to day. In the web UI:

- **Search** finds any film on TMDB. Rate it (½–5★, click the stars), mark it **Watched**, or **Want to watch** it.
- **Film page**: set or clear the rating, change the watched date, remove the film, or mark it "not interested".
- **My films** lists everything you've watched (sort by recent, rating, title or year), with stars you can edit in place.
- **Watchlist** shows films you want to watch. Rating one moves it to My films.

Ratings set in the app always win over imported Letterboxd data. Without an LLM, recommendations
regenerate automatically when you open the home page. A newly rated film affects the director,
cast and genre signals straight away, and the plot-similarity signal after the nightly `embed` run.

The SQLite file is now the only copy of your diary:

- On the Pi, `backup.sh` uploads an encrypted copy every night with restic (see [Backups](#4-backups)).
- `snob export films.csv` and `snob export --watchlist watchlist.csv` write CSVs that letterboxd.com/import accepts, so you can always move your data out.

If you stop logging on Letterboxd, leave out the RSS sync cron line.

## How recommendations work

**Scoring** ([snob/scoring.py](snob/scoring.py)) works out a hybrid score for every unseen
candidate. Weights live in `Weights` and can be overridden with `SNOB_WEIGHTS='{"director": 0.5}'`.

| component   | what it does |
|-------------|--------------|
| similarity  | For each film you rated ≥ 4, its K=50 nearest plot neighbours (sqlite-vec, cosine). A candidate gets credit from its 3 strongest links, weighted by your rating (4★ → 1, 5★ → 2). There is no single averaged "taste vector", so mixed tastes don't blur together. |
| director / cast | Bonus for sharing a director or top-billed actors with liked films. |
| genre       | Your smoothed per-genre rating affinity. |
| tmdb_rec    | Bonus when TMDB's `/recommendations` for a liked film includes it. |
| quality     | Small prior from TMDB vote average (only with ≥ 300 votes). |
| dislike     | Penalty for being a plot neighbour of a film you rated ≤ 2★ or marked "not interested". |

**Rerank** ([snob/rerank.py](snob/rerank.py)): the top 30, plus a compact summary of your
ratings (favourites, dislikes, director and genres), go to Claude. Claude returns its best 10
as structured JSON `{picks: [{tmdb_id, reason}]}`. The code drops any returned id that wasn't
a candidate, and any duplicates. If the call fails, or returns fewer than 10 valid picks, the
list is topped up from the scoring order with the scorer's own reasons, so the page always
renders.

**Caching**: results are stored in `recommendation_cache` together with a `data_version` that
database triggers bump on every rating or feedback change. Feedback hides a film from the
current list straight away. A full regeneration (one LLM call) happens when you press
Regenerate, or after an RSS sync or nightly run that brings new ratings.

**LLM cost**: about 6–8k input tokens and 1k output tokens per regeneration. On the default
`claude-opus-5-5` at `low` effort, that's a few pence each time. Set `SNOB_LLM_MODEL=claude-haiku-5-5`
to make it roughly 40× cheaper. The devcontainer already does this, so development runs on Haiku
and the Pi stays on Opus. Server-side refusal fallback (`fallbacks="default"`) is sent only to
models that support it; Haiku 5.5 doesn't.

### Asking in your own words

The box at the top of "For you" takes prompts like "a nouvelle vague film" or "well rated
whodunnit" ([snob/ask.py](snob/ask.py)). Each prompt works like this:

1. The model returns a plan with up to 25 specific films and TMDB filters (keywords, genres, countries, years, minimum rating).
2. The app resolves the named films on TMDB (the title must match) and runs TMDB `/discover` with the filters, so results aren't limited to the candidate pool.
3. It drops anything you've watched or dismissed, then ranks the rest by how well they match the prompt plus your usual taste score.

Answers are cached for 24 hours per prompt.

The model is chosen by one setting, `SNOB_LLM_PROVIDER`. `auto` picks Claude if `ANTHROPIC_API_KEY` is set, then
OpenRouter if `OPENROUTER_API_KEY` is set, then Gemini if `GEMINI_API_KEY` is set. To try it from a terminal (on the Pi:
`docker exec snob snob ask "…"`), run `snob ask "a nouvelle vague film"`.

- **OpenRouter (free models)**: `SNOB_OPENROUTER_MODEL` is a fallback chain that OpenRouter works through itself, by
  default `nvidia/nemotron-3.5-super-vl:free,baidu/ernie-5.5-flash-preview:free,google/gemma-4-31b-it:free`. The
  free lineup changes, so check openrouter.ai/models (filter by price: free) if they disappear. Free models are rate
  limited, and their providers may keep your prompts: OpenRouter's privacy settings must allow free endpoints, or the
  request is refused. Your prompts include the titles of films you've watched. "For you" stays on the instant
  scoring-only list unless you set `SNOB_LLM_RERANK=on`.

- **Gemini (free tier)**: `SNOB_GEMINI_MODEL` is a fallback chain, by default
  `gemini-3.8-flash,gemini-3.5-flash,gemini-3.1-flash-lite`. The free tier is often overloaded. An
  overloaded model is retried once, a slow one is skipped, and the app gives up after 60 seconds with a
  clear message. With Gemini, "For you" stays on the instant scoring-only list unless you set `SNOB_LLM_RERANK=on`.
- **Claude**: set `ANTHROPIC_API_KEY` and you're done. `auto` prefers Claude, and Claude reranks "For you" too.

### Free options (no API key)

The LLM step is optional, and `SNOB_LLM_PROVIDER` chooses it:

- **`auto`** (the default): uses Claude if `ANTHROPIC_API_KEY` is set. Otherwise you get the
  scoring order, with reasons built from the scores. This costs nothing and works out of the box.
- **`ollama`**: reranks with a local open model through [Ollama](https://ollama.com).
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh    # on the Pi (or the codespace)
  ollama pull qwen2.5:3b                            # ~2 GB; llama3.2:3b also works
  echo "SNOB_LLM_PROVIDER=ollama" >> .env
  ```
  On a Pi 5, expect a few minutes per regeneration and about 2.5 GB of RAM while it runs.
  The sync and nightly jobs regenerate in the background, so you rarely wait on it. If you press
  Regenerate behind nginx, raise `proxy_read_timeout`. A 3B model's picks and reasons are
  plainer than Claude's. Any invalid output falls back to the scoring order.
- **`none`**: always uses the scoring order.

## Evaluation

`snob evaluate [--fraction 0.15 --trials 5 --k 50]` hides a random 15% of your 4.5–5★ films
(over 5 seeded trials), scores everything, and reports:

- **recall@50**: share of hidden favourites that land in the top 50
- **pool coverage**: how many hidden favourites the candidate pool contains at all (the ceiling on what the recommender could ever surface)
- **median rank** of the hidden films

It measures the scoring stage, because the LLM only ever sees the top 30. Try weight changes
without editing code: `snob evaluate --weights '{"similarity": 1.5, "genre": 0}'`.

## Deploy to the Raspberry Pi

Same setup as the workout planner: one Docker container behind a Cloudflare Tunnel and Cloudflare
Access, the SQLite database in a Docker volume, restic backups to R2, and healthchecks.io alerts.
Every request must carry the `Cf-Access-Jwt-Assertion` token that Access adds, and the app checks
it against your team's keys ([snob/access.py](snob/access.py)). Without a valid token, pages are
refused. The only exception is `/healthz`, for the Pi's own uptime check.

### 1. Cloudflare

1. **Tunnel.** In the tunnel you already run for the workout planner, add a public hostname
   (e.g. `movies.example.com`) pointing at `http://localhost:8001`. (Zero Trust → Networks → Tunnels
   → your tunnel → Public Hostname. If you run `cloudflared` from a config file instead, add an
   `ingress` rule before the final catch-all.)
2. **Access.** Zero Trust → Access → Applications → Add a self-hosted application for that hostname,
   with a policy allowing your email. Note its **Application Audience (AUD) tag**. The team name is
   the `<team>` in `<team>.cloudflareaccess.com`, the same as the workout planner's.

### 2. Install and start

```bash
git clone https://github.com/cauimsouza/snob.git ~/snob && cd ~/snob
cp .env.example .env && chmod 600 .env
nano .env        # CF_ACCESS_TEAM_DOMAIN, CF_ACCESS_AUD, TMDB_API_KEY, GEMINI_API_KEY, ...
./start_docker.sh
```

`start_docker.sh` builds the image and (re)starts the `snob` container, with automatic restarts
after a reboot. The app listens on `127.0.0.1:8001` (reachable only through the tunnel) and keeps
its database in the `snob-data` volume at `/app/data/snob.db`. The first build on the Pi takes a
while, because it installs torch for the embedding job.

### 3. Bring your data over

Your diary and the embeddings computed in the codespace are in `data/snob.db` there. Copy it over
rather than rebuilding everything on the Pi:

1. In the codespace: `snob snapshot data/snob-export.db`, then right-click the file in the VS Code
   explorer → **Download**.
2. Copy it to the Pi: `scp snob-export.db pi@<pi>:~/snob/`
3. On the Pi: `./backup.sh put snob-export.db`

`put` checks the file, stops the container, swaps the database in the volume (keeping the old one
as `snob.db.before-put-<timestamp>`), and starts the container again. Open the app through your
Cloudflare hostname and check that your films are there.

### 4. Backups

`backup.sh` works like the workout planner's. It copies the database while the app keeps running
(`VACUUM INTO`), checks the copy, and uploads it with restic. Snapshots are tagged `snob`, so it
can **share the workout planner's restic repository and password**, with separate retention and
restores.

```bash
cp backup.env.example backup.env && chmod 600 backup.env
nano backup.env      # same RESTIC_REPOSITORY / R2 keys / RESTIC_PASSWORD as the workout planner
./backup.sh          # first backup (run ./backup.sh init first only for a new repository)
./backup.sh restic snapshots --tag snob
```

Restoring:

```bash
./backup.sh restore            # latest snapshot -> ./snob-restore-<timestamp>.db (checked)
./backup.sh restore 1a2b3c4d   # or a specific one
./backup.sh put ./snob-restore-<timestamp>.db
```

Try a restore once after setting up, to know the backups work. `snob export films.csv` also
writes a Letterboxd-importable CSV of your diary, if you ever want your data elsewhere.

### 5. Scheduled jobs and alerts

`crontab -e` as the user that runs Docker (it must run `docker` without `sudo`, and must be the
same user every time, because restores find snapshots by their path in that user's home):

```
# Nightly: refresh the candidate pool, fetch details, embed new films, regenerate recommendations
0 4 * * *    /home/pi/snob/jobs.sh nightly  >> /home/pi/snob-jobs.log 2>&1
# Backup after the workout planner's (03:30), so the two never lock the shared repository at once
45 3 * * *   /home/pi/snob/backup.sh        >> /home/pi/snob-backup.log 2>&1
# Uptime check
*/5 * * * *  /home/pi/snob/jobs.sh uptime   >> /home/pi/snob-jobs.log 2>&1
# Only if you still log films on Letterboxd: pull the diary RSS every 3 hours
# 15 */3 * * * /home/pi/snob/jobs.sh sync   >> /home/pi/snob-jobs.log 2>&1
```

Adjust the paths. On [healthchecks.io](https://healthchecks.io), create one check per job and put the
ping URLs in `backup.env`:

| setting | check period | you're emailed when |
|---|---|---|
| `HEALTHCHECK_URL` | 1 day | the backup fails or doesn't run |
| `HEALTHCHECK_URL_NIGHTLY` | 1 day | the nightly job fails or doesn't run |
| `HEALTHCHECK_URL_APP` | 5 minutes (grace 10) | the app stops answering (or the Pi is down) |
| `HEALTHCHECK_URL_SYNC` | 3 hours | the Letterboxd sync fails (only if you use it) |

The nightly job also keeps 14 dated copies in the volume (`/app/data/backups/`), as a quick undo.

### Updating

```bash
./backup.sh
git pull
./start_docker.sh
```

`start_docker.sh` builds the new image while the old container keeps serving, then swaps them. It
never touches the `snob-data` volume, and new columns are added to the database on startup. Logs:
`docker logs snob`.

## Tests

```bash
pytest
```

The tests cover CSV parsing and TMDB matching, RSS parsing and upsert idempotency, TMDB
retries and caching, scoring, LLM response validation and fallback, the web flow, and the
evaluation. They run offline, with fake TMDB and Claude clients.

## Attribution

This product uses the TMDB API but is not endorsed or certified by TMDB. The notice and the
TMDB logo are on the app's `/about` page, which also credits JustWatch for streaming-availability data.
