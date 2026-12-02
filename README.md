# snob

A self-hosted film diary and recommender for one person. You log what you watch and rate it
(½–5★), keep a watchlist, and get recommendations shaped by your own ratings. You can also ask in
your own words, like "a nouvelle vague film" or "well rated whodunnit".

It runs on a Raspberry Pi behind Cloudflare Access: one Python service (FastAPI + HTMX) and one
SQLite file, with `sqlite-vec` for plot embeddings. Film data comes from [TMDB](https://www.themoviedb.org).
You can import your history from Letterboxd once, or keep logging there and sync it automatically.

- [Using the app](#using-the-app)
- [AI models (optional)](#ai-models-optional)
- [Development](#development)
- [Deploying to the Raspberry Pi](#deploying-to-the-raspberry-pi): setup, moving your data, backups, scheduled jobs, updating
- [Commands](#commands)
- [How it works](docs/architecture.md) (for changing the code)

## Using the app

| page | what it's for |
|---|---|
| **For you** | Ten films picked for your taste, each with a reason, plus an **Ask** box for requests in your own words. |
| **My films** | Everything you've watched, sortable by date, rating, title or year. Click the stars to change a rating. |
| **Watchlist** | Films you want to watch. Rating one moves it to My films. |
| **Search** | Any film on TMDB, with director and country. Rate it, mark it watched, or add it to your watchlist. |
| **Film page** | Plot, cast and TMDB rating. Change the watched date, clear the rating, remove the film, or mark it "not interested". |

Every card works the same way:
- **Rate:** click the stars. Hovering shows the rating a click would give, like "3½".
- **Watched / Want to watch:** buttons under the stars.
- **Clear rating, change date, remove:** in a separate column on the right of the card.

**Recommendations update as you go.** Rating a film, marking it watched or dismissing it changes
your profile straight away. "For you" rebuilds itself the next time you open it, in about a
second. A newly logged film counts for its director, cast and genres immediately, and for plot
similarity after that night's job has embedded it.

**Asking.** The Ask box turns a request like "a nouvelle vague film" into suggestions you haven't
seen, ranked by your taste. Each one explains how it fits the request and how it relates to your
ratings. This needs an AI model (see below). Answers are cached for 24 hours.

**Letterboxd.** Ratings set in the app always win over imported ones. If you still log on
Letterboxd, the diary RSS sync can keep pulling new entries; otherwise, skip it.

**Your data stays yours.** On the Pi, an encrypted copy goes to R2 every night. `snob export
films.csv` (and `--watchlist`) writes CSVs that letterboxd.com/import accepts.

## AI models (optional)

Without any AI key, everything works except the Ask box. "For you" then uses its own scoring,
with reasons built from the scores (e.g. "Directed by Éric Rohmer (A Summer's Tale ★5)").

With a key, you also get:
- **the Ask box**;
- **an AI-ranked "For you"**, optional: the AI picks the final ten from the top 30 and writes the reasons.

`SNOB_LLM_PROVIDER=auto`, the default, uses the first key it finds: Claude, then OpenRouter, then
Gemini. Set `SNOB_LLM_PROVIDER` to `anthropic`, `openrouter`, `gemini`, `ollama` or `none` to choose explicitly.

| provider | key | default models | notes |
|---|---|---|---|
| **OpenRouter** | `OPENROUTER_API_KEY` | free: `nvidia/nemotron-3.5-super-vl:free`, `baidu/ernie-5.5-flash-preview:free`, `google/gemma-4-31b-it:free` | Free models are rate limited and slower, and free providers may keep your prompts. OpenRouter's privacy settings must allow free endpoints. For a fast, reliable paid option, set `SNOB_OPENROUTER_MODEL=anthropic/claude-haiku-5.5,anthropic/claude-sonnet-5.5` (about $0.002 per prompt). |
| **Gemini** | `GEMINI_API_KEY` | `gemini-3.8-flash`, `gemini-3.5-flash`, `gemini-3.1-flash-lite` | Free tier, often overloaded. The app gives up after 60 seconds with a clear message. |
| **Claude** | `ANTHROPIC_API_KEY` | `claude-opus-5-5` | Set `SNOB_LLM_MODEL=claude-haiku-5-5` for about 40× cheaper. |
| **Ollama** | none (local) | `qwen2.5:3b` | Runs on the Pi itself, free and private, but slow (minutes per answer) and plainer. |

The model settings (`SNOB_OPENROUTER_MODEL`, `SNOB_GEMINI_MODEL`) are fallback lists: if a model
is down, overloaded or cuts its answer short, the next one is tried. The page shows which model
answered.

**AI ranking of "For you"** is on by default for Claude and Ollama. It's off for the free hosted
tiers, because a slow or failing model would make the page slow. Change it with `SNOB_LLM_RERANK=on`
or `off`. When it's on, "For you" no longer rebuilds itself after each rating; press
**Regenerate** instead.

**Privacy:** prompts to the AI include your request and the titles of films you've watched (no
ratings, no personal details).

To try a prompt from the terminal and see where the time goes:

```bash
snob ask --fresh "well rated whodunnit"      # on the Pi: docker exec snob snob ask --fresh "…"
```

## Development

GitHub Codespaces:

1. Add Codespaces secrets: `TMDB_API_KEY` and optionally an AI key (`OPENROUTER_API_KEY`,
   `GEMINI_API_KEY` or `ANTHROPIC_API_KEY`). Add `LETTERBOXD_USER` too if you use the RSS sync.
2. Open the codespace. The devcontainer (Python 3.12) creates `.venv` and installs everything,
   with CPU-only torch.
3. `source .venv/bin/activate`

Secrets come only from environment variables or the git-ignored `.env`. Never commit them.

**First run with your Letterboxd history** (Settings → Data → Export on Letterboxd, unzip into `data/letterboxd/`):

```bash
snob import-csv --ratings data/letterboxd/ratings.csv --watched data/letterboxd/watched.csv
snob unmatched                          # films it couldn't match (also in data/unmatched.csv)
snob fuzzy-matches                      # matched on year only: worth a glance
snob match https://boxd.it/xxxx 12345   # fix one by hand (the number is in the film's TMDB URL)

snob build-pool        # candidate pool: ~5k top-rated + ~1k popular + TMDB recommendations for your 4★+ films
snob enrich            # director, cast, keywords, countries for all of them (~6k requests, a few minutes)
snob embed             # plot embeddings (all-MiniLM-L6-v2) into sqlite-vec
snob evaluate          # recall@50 on hidden favourites (see docs/architecture.md)
snob serve --host 0.0.0.0     # http://localhost:8000 (forwarded by Codespaces)
```

Starting without Letterboxd works too: run `build-pool`, `enrich` and `embed`, then log films
through Search.

Without `CF_ACCESS_TEAM_DOMAIN` and `CF_ACCESS_AUD`, the app doesn't check logins. That's what you
want in development; on the Pi they're required.

**Tests:** `pytest`. They run offline with fake TMDB and AI clients. They cover CSV import and TMDB
matching, RSS sync, the TMDB client, scoring, the diary, the Ask pipeline and every AI provider's
error handling, Cloudflare Access checks, the web pages, and the evaluation.

## Deploying to the Raspberry Pi

The same setup as the workout planner:
- one Docker container behind a Cloudflare Tunnel and Cloudflare Access;
- the SQLite database in a Docker volume;
- restic backups to R2, with healthchecks.io alerts.

The app checks the `Cf-Access-Jwt-Assertion` token that Access adds to every request
([snob/access.py](snob/access.py)), and refuses requests without a valid one. The only exception is
`/healthz`, for the Pi's own uptime check.

### 1. Cloudflare

1. **Tunnel.** In your existing tunnel, add a public hostname (e.g. `movies.example.com`) pointing
   at `http://localhost:8001`. In the dashboard: Zero Trust → Networks → Tunnels → your tunnel →
   Public Hostname. If `cloudflared` runs from a config file, add an `ingress` rule before the
   final catch-all instead.
2. **Access.** Zero Trust → Access → Applications → add a self-hosted application for that
   hostname, with a policy allowing your email. Note its **Application Audience (AUD) tag**. The
   team name is the `<team>` in `<team>.cloudflareaccess.com`.

### 2. Install and start

```bash
git clone https://github.com/cauimsouza/snob.git ~/snob && cd ~/snob
cp .env.example .env && chmod 600 .env
nano .env            # CF_ACCESS_TEAM_DOMAIN, CF_ACCESS_AUD, TMDB_API_KEY, and an AI key if you want one
./start_docker.sh
```

`start_docker.sh` builds the image and (re)starts the `snob` container, which restarts
automatically after a reboot:
- **Port:** the app listens on `127.0.0.1:8001`, so it's reachable only through the tunnel.
- **Data:** the database lives in the `snob-data` volume, at `/app/data/snob.db`.
- **Build time:** the first build takes a while because it installs torch. Later builds after a code change take seconds.

`.env` is passed to Docker as-is. Don't put a comment at the end of a line: it becomes part of the value.

### 3. Bring your data over

There are two ways to get the data from the codespace to the Pi.

**Your diary only (works through a browser SSH session).** The Pi rebuilds everything else (the
candidate pool, film details, embeddings) itself:

```bash
snob export-diary          # in the codespace: prints a ~1 KB block of text
```

Paste the whole block into the Pi's terminal, in `~/snob`: it writes `diary.txt` and imports it.
Then, on the Pi:

```bash
rm diary.txt
./jobs.sh weekly           # first build of the pool and embeddings: 20–30 minutes
```

**The whole database (if you can copy files to the Pi).** This keeps the embeddings computed in the codespace:

```bash
snob snapshot data/snob-export.db     # in the codespace, then copy the file to ~/snob on the Pi
./backup.sh put snob-export.db        # on the Pi
```

`put` does the following:
- checks the file;
- stops the container;
- swaps the database in the volume, keeping the old one as `snob.db.before-put-<timestamp>`;
- waits until the app is back up.

To copy files through a Cloudflare-tunnelled SSH from a laptop, use
`scp -o ProxyCommand="cloudflared access ssh --hostname <ssh hostname>" …`.

### 4. Backups

`backup.sh` works like the workout planner's: it copies the database while the app keeps running
(`VACUUM INTO`), checks the copy, and uploads it with restic. Snapshots are tagged `snob`, so it
**shares the workout planner's restic repository and password**, with separate retention and
restores.

```bash
cp backup.env.example backup.env && chmod 600 backup.env
nano backup.env      # RESTIC_REPOSITORY, R2 keys and RESTIC_PASSWORD: the same as the workout planner's
./backup.sh          # first backup (run ./backup.sh init first only for a brand-new repository)
./backup.sh restic snapshots --tag snob
```

Retention: the last 7 daily, 8 weekly and 24 monthly snapshots (`KEEP` in `backup.env`).

**Restoring:**

```bash
./backup.sh restore              # latest snapshot -> ./snob-restore-<timestamp>.db, checked
./backup.sh restore 1a2b3c4d     # or a specific snapshot
./backup.sh put ./snob-restore-<timestamp>.db    # only to actually roll back
```

`restore` alone changes nothing in the app, so it's safe to run as a test.

### 5. Scheduled jobs and alerts

Run `crontab -e` as the user that runs Docker. That user must be able to run `docker` without
`sudo`, and must always be the same user, because restores find snapshots by their path in that
user's home. Cron needs absolute paths, so replace `/home/pi` with your home folder:

```
# Backup after the workout planner's (03:30), so the two never lock the shared repository at once
45 3 * * *   /home/pi/snob/backup.sh        >> /home/pi/snob-backup.log 2>&1
# Fridays: refresh the candidate pool and film details from TMDB, so "For you" is fresh for the weekend
0 4 * * 5    /home/pi/snob/jobs.sh weekly   >> /home/pi/snob-jobs.log 2>&1
# Other nights: embed new films, fetch TMDB recommendations for new favourites, rebuild "For you" if you rated something
0 4 * * 0-4,6 /home/pi/snob/jobs.sh nightly >> /home/pi/snob-jobs.log 2>&1
# Uptime check
*/5 * * * *  /home/pi/snob/jobs.sh uptime   >> /home/pi/snob-jobs.log 2>&1
# Only if you still log films on Letterboxd: pull the diary RSS every 3 hours
# 15 */3 * * * /home/pi/snob/jobs.sh sync   >> /home/pi/snob-jobs.log 2>&1
```

`crontab -l` prints what's installed.

On [healthchecks.io](https://healthchecks.io), create a check for each job you want alerts for, and
put its ping URL in `backup.env`. All of them are optional; an empty URL is skipped.

| setting | period | you're emailed when |
|---|---|---|
| `HEALTHCHECK_URL` | 1 day | the backup fails or doesn't run (the one that matters most) |
| `HEALTHCHECK_URL_APP` | 5 minutes, grace 10 | the app, the container or the whole Pi stops answering |
| `HEALTHCHECK_URL_WEEKLY` | 7 days | the weekly job fails (the candidate pool and film details would go stale) |
| `HEALTHCHECK_URL_NIGHTLY` | 2 days | the nightly job fails (it doesn't run on Fridays, hence 2 days) |
| `HEALTHCHECK_URL_SYNC` | 3 hours | the Letterboxd sync fails (only if you use it) |

The nightly and weekly jobs also keep 14 dated copies inside the volume (`/app/data/backups/`), as a quick undo.

To refresh from TMDB on a different day, change the `5` in the weekly line and the `0-4,6` in the
nightly line to match. The cache lifetimes are set just under a whole number of weeks (see
[docs/architecture.md](docs/architecture.md#tmdb-data-and-caching)), so any day works as long as it's once a week.

### Checking that backups work

| when | how | expect |
|---|---|---|
| After setting up | `env -i HOME=$HOME PATH=/usr/bin:/bin bash -c "$HOME/snob/backup.sh"` (runs it with cron's sparse environment) | "Backup done" |
| The next morning | `tail -5 ~/snob-backup.log` and `./backup.sh restic snapshots --tag snob` | a snapshot from around 03:45 |
| If the log is empty | `journalctl -u cron --since "today 03:40" --until "today 04:00"` | whether cron ran the job |
| Monthly | `./backup.sh restore && rm snob-restore-*.db` | "integrity ok" and the same number of films as My films |
| Occasionally | `./backup.sh restic check --read-data-subset=5%` | no errors (checks the shared repository and re-reads 5% of the data) |

### Updating

```bash
cd ~/snob && ./backup.sh && git pull && ./start_docker.sh
```

`start_docker.sh` builds the new image while the old container keeps serving, then swaps them.
It never touches the `snob-data` volume, and new database columns are added on startup. Logs:
`docker logs snob`, `~/snob-jobs.log` and `~/snob-backup.log`.

## Commands

Run them with `snob <command>` in the codespace, or `docker exec snob snob <command>` on the Pi.

| command | what it does |
|---|---|
| `ask "…" [--fresh]` | recommendations for a prompt, with timings (`--fresh` skips the 24-hour cache) |
| `recommend [--if-stale] [--no-llm]` | rebuild "For you" and print it |
| `weekly` | local backup, then `build-pool`, `enrich`, `embed`, and `recommend` (the only job that makes bulk TMDB requests) |
| `nightly` | local backup, TMDB recommendations for new favourites, details for films without any, `embed`, and `recommend --if-stale` |
| `build-pool` | fetch the candidate pool from TMDB |
| `enrich` | fetch details for films that lack them, and refresh those that are due |
| `embed [--reembed]` | compute plot embeddings for films without one |
| `evaluate [--trials 30] [--weights '{"director": 1.5}']` | offline recall@50 |
| `import-csv`, `unmatched`, `fuzzy-matches`, `match URI ID` | Letterboxd export import and fixing matches |
| `sync-rss` | pull new Letterboxd diary entries |
| `export FILE [--watchlist]` | Letterboxd-importable CSV of your films or watchlist |
| `export-diary`, `import-diary [FILE]` | move your diary between machines as pasteable text |
| `snapshot FILE`, `backup` | consistent copy of the database; dated local copies |
| `serve` | run the web UI |

On the Pi, `backup.sh` (restic) and `jobs.sh` (scheduled jobs) run on the host, not inside the container.

## Attribution

This product uses the TMDB API but is not endorsed or certified by TMDB. The notice and TMDB logo
are on the app's `/about` page, which also credits JustWatch for streaming-availability data.
