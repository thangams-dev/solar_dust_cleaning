#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/thanga-inc-5829/solar_project"
STREAMLIT="$ROOT/.venv/bin/streamlit"
PID_FILE="$ROOT/captures/dashboard.pid"

if [ ! -f "$PID_FILE" ]; then
    printf 'No dashboard PID file found.\n'
    exit 0
fi

server_pid="$(cat "$PID_FILE")"
case "$server_pid" in
    ''|*[!0-9]*)
        printf 'Dashboard PID file is invalid; no process was stopped.\n' >&2
        exit 1
        ;;
esac

if ! mapfile -d '' -t process_args <"/proc/$server_pid/cmdline" 2>/dev/null; then
    printf 'PID %s is not the dashboard Streamlit process; no process was stopped.\n' "$server_pid" >&2
    exit 1
fi

matches_dashboard=0
for ((index = 0; index + 2 < ${#process_args[@]}; index += 1)); do
    if [[ "${process_args[index]}" == "$STREAMLIT" \
        && "${process_args[index + 1]}" == "run" \
        && "${process_args[index + 2]}" == "app.py" ]]; then
        matches_dashboard=1
        break
    fi
done
if [ "$matches_dashboard" -ne 1 ]; then
    printf 'PID %s is not the dashboard Streamlit process; no process was stopped.\n' "$server_pid" >&2
    exit 1
fi

kill "$server_pid"
for _ in $(seq 1 10); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        if [ "$(cat "$PID_FILE" 2>/dev/null || true)" = "$server_pid" ]; then
            rm -f "$PID_FILE"
        fi
        printf 'Dashboard stopped.\n'
        exit 0
    fi
    sleep 1
done

printf 'Dashboard process %s did not exit after SIGTERM.\n' "$server_pid" >&2
exit 1
