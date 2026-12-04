#!/usr/bin/env bash
# Start the run queue once the data disk is there.
#
# NM_DATA_ROOT comes from the environment, or from the .env file at the repository root.
# The data disk is mounted by the desktop after login, so the folder may not exist yet.
# This script waits for it (it never creates it), then starts the runner.
#   NMU_WAIT_SECONDS   seconds between checks (default 30)
# Log: $NM_DATA_ROOT/logs/queue.log (stderr while the disk is missing).
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -z "${NM_DATA_ROOT:-}" ] && [ -f "$REPO/.env" ]; then
    line="$(grep -E '^[[:space:]]*NM_DATA_ROOT[[:space:]]*=' "$REPO/.env" | tail -n 1)"
    value="${line#*=}"
    value="${value#"${value%%[![:space:]]*}"}"   # trim leading spaces
    value="${value%"${value##*[![:space:]]}"}"   # trim trailing spaces
    case "$value" in
        \"*\") value="${value:1:${#value}-2}" ;;
        \'*\') value="${value:1:${#value}-2}" ;;
    esac
    NM_DATA_ROOT="$value"
fi
NM_DATA_ROOT="${NM_DATA_ROOT/#\~/$HOME}"

if [ -z "$NM_DATA_ROOT" ]; then
    echo "run_queue.sh: NM_DATA_ROOT is not set. Set it in the environment or in $REPO/.env." >&2
    exit 2
fi
export NM_DATA_ROOT

WAIT="${NMU_WAIT_SECONDS:-30}"
if [ ! -d "$NM_DATA_ROOT" ]; then
    echo "$(date '+%F %T') run_queue.sh: waiting for the data folder (checking every ${WAIT} s)." >&2
    while [ ! -d "$NM_DATA_ROOT" ]; do
        sleep "$WAIT"
    done
    appeared=1
fi

mkdir -p "$NM_DATA_ROOT/logs"
exec >>"$NM_DATA_ROOT/logs/queue.log" 2>&1
if [ "${appeared:-0}" = 1 ]; then
    echo "$(date '+%F %T') run_queue.sh: the data folder is available."
fi
echo "$(date '+%F %T') run_queue.sh: starting the runner."

export PATH="$HOME/.pixi/bin:$PATH"
cd "$REPO" || exit 1
exec pixi run python scripts/jobqueue.py run
