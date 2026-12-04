#!/usr/bin/env bash
# Install the systemd USER unit for the run queue (no sudo). It only prepares the unit:
# it does not enable or start it. Enabling is a separate step, printed at the end.
#   install_queue_service.sh [--dir DIR] [--no-reload]
#     --dir DIR     write the unit to DIR (default ~/.config/systemd/user)
#     --no-reload   skip "systemctl --user daemon-reload" (used by the tests)
set -eu

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
RELOAD=1
while [ $# -gt 0 ]; do
    case "$1" in
        --dir) DEST="$2"; shift 2 ;;
        --no-reload) RELOAD=0; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

case "$REPO" in
    *[[:space:]%]*)
        echo "The repository path contains a space or a % sign. systemd cannot use it." >&2
        exit 1 ;;
esac

mkdir -p "$DEST"
template="$(cat "$REPO/scripts/systemd/nmu-queue.service.in")"
printf '%s\n' "${template//@REPO@/$REPO}" > "$DEST/nmu-queue.service"
echo "Wrote $DEST/nmu-queue.service"

if [ "$RELOAD" = 1 ]; then
    systemctl --user daemon-reload
    echo "Ran: systemctl --user daemon-reload"
fi

echo
echo "The service is NOT enabled yet. To enable it and start it now, run:"
echo "  systemctl --user enable --now nmu-queue.service"
