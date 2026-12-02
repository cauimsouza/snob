#!/bin/bash
# Scheduled jobs for the snob container, each reporting to healthchecks.io so you're emailed when
# one fails or stops running. Ping URLs come from backup.env (see backup.env.example). Run from cron.
#
#   ./jobs.sh weekly    Refresh the candidate pool and film details from TMDB, embed, regenerate
#   ./jobs.sh nightly   Embed new films, fetch recommendations for new favourites, regenerate if needed
#   ./jobs.sh sync      Pull new Letterboxd diary entries (only if you still log on Letterboxd)
#   ./jobs.sh uptime    Check that the web app answers

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${BACKUP_CONFIG:-$SCRIPT_DIR/backup.env}"
if [[ -f "$CONFIG" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$CONFIG"
    set +a
fi

CONTAINER="${CONTAINER:-snob}"
PORT="${SNOB_PORT:-8001}"

ping_healthcheck() { # $1: URL (may be empty), $2: "" | "/start" | "/fail"
    if [[ -n "$1" ]]; then
        curl -fsS -m 10 --retry 3 -o /dev/null "$1$2" || echo "Couldn't ping $1$2" >&2
    fi
}

run() { # $1: job name, $2: ping URL, rest: command
    local name="$1" url="$2"
    shift 2
    echo "$(date '+%F %T') $name: starting"
    ping_healthcheck "$url" /start
    if "$@"; then
        ping_healthcheck "$url" ""
        echo "$(date '+%F %T') $name: done"
    else
        ping_healthcheck "$url" /fail
        echo "$(date '+%F %T') $name: FAILED" >&2
        exit 1
    fi
}

case "${1:-}" in
    weekly) run weekly "${HEALTHCHECK_URL_WEEKLY:-}" docker exec "$CONTAINER" snob weekly ;;
    nightly) run nightly "${HEALTHCHECK_URL_NIGHTLY:-}" docker exec "$CONTAINER" snob nightly ;;
    sync) run sync "${HEALTHCHECK_URL_SYNC:-}" docker exec "$CONTAINER" sh -c 'snob sync-rss && snob recommend --if-stale' ;;
    uptime) run uptime "${HEALTHCHECK_URL_APP:-}" curl -fsS -m 10 -o /dev/null "http://127.0.0.1:$PORT/healthz" ;;
    *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1 ;;
esac
