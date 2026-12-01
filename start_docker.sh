#!/bin/bash
# Build the image and (re)start the `snob` container. The database lives in the `snob-data`
# volume, which is never replaced. The app listens on 127.0.0.1:${SNOB_PORT:-8001} (reachable only
# through the Cloudflare Tunnel).
set -euo pipefail
cd "$(dirname "$0")"

PORT="${SNOB_PORT:-8001}"

if [[ ! -f .env ]]; then
    echo "Missing .env: copy .env.example to .env and fill it in." >&2
    exit 1
fi
if ! grep -qE '^CF_ACCESS_AUD=.+' .env || ! grep -qE '^CF_ACCESS_TEAM_DOMAIN=.+' .env; then
    echo "Warning: CF_ACCESS_TEAM_DOMAIN / CF_ACCESS_AUD are not set in .env, so the app will not check" >&2
    echo "Cloudflare Access logins." >&2
fi

# Build first, so the old container keeps serving while the image builds.
docker build -t snob .
docker stop snob 2>/dev/null || true
docker rm snob 2>/dev/null || true
docker run -d --name snob --restart unless-stopped \
    -p "127.0.0.1:$PORT:8000" \
    -v snob-data:/app/data \
    --env-file .env \
    snob
echo "snob is running on 127.0.0.1:$PORT"
