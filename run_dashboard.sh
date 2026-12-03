#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/thanga-inc-5829/solar_project"
APP_DIR="$ROOT/Solar_proj"
STREAMLIT="$ROOT/.venv/bin/streamlit"
CAPTURES="$ROOT/captures"
LOG_FILE="$CAPTURES/dashboard.log"
PID_FILE="$CAPTURES/dashboard.pid"
URL="http://127.0.0.1:8501"

port_is_listening() {
    ss -H -ltn 'sport = :8501' 2>/dev/null | grep -q .
}

if port_is_listening; then
    xdg-open "$URL"
    exit 0
fi

mkdir -p "$CAPTURES"
cd "$APP_DIR"
nohup "$STREAMLIT" run app.py \
    --server.address 127.0.0.1 \
    --server.port 8501 \
    --server.headless true \
    >"$LOG_FILE" 2>&1 </dev/null &
server_pid=$!
printf '%s\n' "$server_pid" >"$PID_FILE"

for _ in $(seq 1 15); do
    if port_is_listening; then
        xdg-open "$URL"
        exit 0
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        break
    fi
    sleep 1
done

printf 'Dashboard did not start listening on port 8501 within 15 seconds.\n' >&2
if [ -f "$LOG_FILE" ]; then
    tail -n 40 "$LOG_FILE" >&2
fi
exit 1
