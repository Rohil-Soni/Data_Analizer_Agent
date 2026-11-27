#!/usr/bin/env bash
# Start (or update) a local freellmapi instance. See docs/FREELLMAPI_SETUP.md.
# Usage: scripts/start_freellmapi.sh [docker|source]   (default: docker)
set -euo pipefail

MODE="${1:-docker}"
DIR="${FREELLMAPI_DIR:-$HOME/freellmapi}"
PORT="${FREELLMAPI_PORT:-3001}"

if [ ! -d "$DIR" ]; then
  echo "Cloning freellmapi into $DIR"
  git clone https://github.com/tashfeenahmed/freellmapi.git "$DIR"
fi
cd "$DIR"

if [ ! -f .env ]; then
  if command -v openssl >/dev/null 2>&1; then
    KEY="$(openssl rand -hex 32)"
  else
    KEY="$(node -e 'console.log(require("crypto").randomBytes(32).toString("hex"))')"
  fi
  printf "ENCRYPTION_KEY=%s\nPORT=%s\n" "$KEY" "$PORT" > .env
  echo "Wrote $DIR/.env (keep ENCRYPTION_KEY stable: it encrypts your provider keys)."
fi

case "$MODE" in
  docker)
    docker compose up -d
    echo "freellmapi is starting: dashboard and API on http://localhost:$PORT"
    echo "Follow logs with: docker compose -f $DIR/docker-compose.yml logs -f freellmapi"
    ;;
  source)
    [ -d node_modules ] || npm install
    echo "API on :$PORT, dashboard on http://localhost:5173 (Ctrl+C to stop)"
    exec npm run dev
    ;;
  *)
    echo "Unknown mode '$MODE'. Use 'docker' or 'source'." >&2
    exit 1
    ;;
esac
