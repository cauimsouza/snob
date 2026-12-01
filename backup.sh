#!/bin/bash
# Back up snob's database to a restic repository (e.g. a Cloudflare R2 bucket), without stopping
# the app. Settings come from backup.env next to this script (see backup.env.example). Same design
# as the workout planner's backup.sh; both apps can share one restic repository (tags keep them apart).
#
#   ./backup.sh                  Take a backup, then delete snapshots older than the retention policy
#   ./backup.sh init             Create the restic repository (once; skip if you reuse an existing one)
#   ./backup.sh restore [ID]     Save a snapshot's database (default: latest) to the current folder
#   ./backup.sh put FILE         Replace the app's database with FILE (keeps a copy of the current one)
#   ./backup.sh restic ARGS...   Run any restic command with the settings loaded, e.g. "snapshots"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${BACKUP_CONFIG:-$SCRIPT_DIR/backup.env}"

CONTAINER="${CONTAINER:-snob}"
VOLUME="${VOLUME:-snob-data}"
DATABASE="${DATABASE:-/app/data/snob.db}"
TAG=snob
# The snapshot is always uploaded from this path, so `restore` knows where to find it in a backup.
STAGING_DIR="${STAGING_DIR:-$HOME/.cache/snob-backup}"
STAGING_FILE="$STAGING_DIR/snob.db"
SNAPSHOT_IN_CONTAINER=/tmp/snob-backup.db

load_config() {
    if [[ ! -f "$CONFIG" ]]; then
        echo "Missing $CONFIG: copy backup.env.example to backup.env and fill it in." >&2
        exit 1
    fi
    set -a
    # shellcheck source=/dev/null
    source "$CONFIG"
    set +a
    : "${RESTIC_REPOSITORY:?Set RESTIC_REPOSITORY in $CONFIG}"
    : "${AWS_ACCESS_KEY_ID:?Set AWS_ACCESS_KEY_ID in $CONFIG}"
    : "${AWS_SECRET_ACCESS_KEY:?Set AWS_SECRET_ACCESS_KEY in $CONFIG}"
    if [[ -z "${RESTIC_PASSWORD:-}" && -z "${RESTIC_PASSWORD_FILE:-}" ]]; then
        echo "Set RESTIC_PASSWORD or RESTIC_PASSWORD_FILE in $CONFIG." >&2
        exit 1
    fi
    KEEP="${KEEP:---keep-daily 7 --keep-weekly 8 --keep-monthly 24}"
}

ping_healthcheck() { # $1: "" on success, "/fail" on failure
    if [[ -n "${HEALTHCHECK_URL:-}" ]]; then
        curl -fsS -m 10 --retry 3 -o /dev/null "$HEALTHCHECK_URL$1" || echo "Couldn't ping $HEALTHCHECK_URL$1" >&2
    fi
}

backup() {
    trap 'ping_healthcheck /fail' ERR
    echo "$(date '+%F %T') Backing up $DATABASE from $CONTAINER"

    # VACUUM INTO makes a consistent copy while the app keeps running, then the copy is checked.
    # (The sqlite-vec tables are ordinary tables underneath, so this works without the extension.)
    docker exec "$CONTAINER" python -c "
import os, sqlite3, sys
out = '$SNAPSHOT_IN_CONTAINER'
if os.path.exists(out):
    os.remove(out)
sqlite3.connect('$DATABASE').execute('VACUUM INTO ?', (out,))
result = sqlite3.connect(out).execute('PRAGMA integrity_check').fetchone()[0]
if result != 'ok':
    sys.exit(f'Integrity check failed: {result}')
"
    mkdir -p "$STAGING_DIR"
    docker cp "$CONTAINER:$SNAPSHOT_IN_CONTAINER" "$STAGING_FILE"
    docker exec "$CONTAINER" rm -f "$SNAPSHOT_IN_CONTAINER"

    restic backup --tag "$TAG" "$STAGING_FILE"
    # shellcheck disable=SC2086 # KEEP holds several options
    restic forget --tag "$TAG" $KEEP --prune
    rm -f "$STAGING_FILE"

    ping_healthcheck ""
    echo "$(date '+%F %T') Backup done"
}

check_file() {
    python3 -c "
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
result = db.execute('PRAGMA integrity_check').fetchone()[0]
if result != 'ok':
    sys.exit(f'Integrity check failed: {result}')
n = db.execute('SELECT COUNT(*) FROM ratings').fetchone()[0]
print(f'{sys.argv[1]}: integrity ok, {n} films in your diary')
" "$1"
}

restore() {
    local snapshot="${1:-latest}"
    local out
    out="$PWD/snob-restore-$(date +%Y%m%d%H%M%S).db"
    restic dump --tag "$TAG" "$snapshot" "$STAGING_FILE" > "$out"
    check_file "$out"
    echo "Saved snapshot $snapshot to $out"
    echo
    echo "To make it the app's database:  $0 put $out"
}

put() {
    local file="${1:?Usage: $0 put FILE}"
    file="$(cd "$(dirname "$file")" && pwd)/$(basename "$file")"
    check_file "$file"
    local keep
    keep="snob.db.before-put-$(date +%Y%m%d%H%M%S)"
    docker stop "$CONTAINER" >/dev/null
    # Swap the file inside the volume. The -wal/-shm files belong to the old database and must go.
    docker run --rm --entrypoint sh -v "$VOLUME:/app/data" -v "$file:/incoming.db:ro" snob -c "
        set -e
        if [ -f $DATABASE ]; then cp $DATABASE /app/data/$keep; fi
        rm -f $DATABASE-wal $DATABASE-shm
        cp /incoming.db $DATABASE
    "
    docker start "$CONTAINER" >/dev/null
    for _ in $(seq 30); do
        if docker exec "$CONTAINER" python -c \
            "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    echo "Replaced the database with $file (the previous one is kept in the volume as $keep)."
}

case "${1:-backup}" in
    backup) load_config; backup ;;
    init) load_config; restic init ;;
    restore) load_config; shift; restore "$@" ;;
    put) shift; put "$@" ;;
    restic) load_config; shift; restic "$@" ;;
    *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1 ;;
esac
