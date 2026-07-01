#!/bin/bash
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PLIST_SRC="$REPO/scripts/com.meeting-notes.obs-watcher.plist"
PLIST_DST="$HOME/Library/LaunchAgents/com.meeting-notes.obs-watcher.plist"
LABEL="com.meeting-notes.obs-watcher"

usage() {
    echo "Usage: $0 {install|uninstall|status|logs}"
}

install_service() {
    if [[ ! -x "$REPO/.venv/bin/python" ]]; then
        echo "Missing venv. Run: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
        exit 1
    fi

  mkdir -p "$HOME/Library/LaunchAgents"
  cp "$PLIST_SRC" "$PLIST_DST"
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$PLIST_DST"
  launchctl enable "gui/$(id -u)/$LABEL"
  echo "Installed. The watcher will auto-start when OBS is open."
  echo "Logs: $REPO/obs-watcher.log"
}

uninstall_service() {
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    rm -f "$PLIST_DST"
    echo "Uninstalled."
}

status_service() {
    launchctl print "gui/$(id -u)/$LABEL" 2>/dev/null || echo "Not installed"
    echo ""
    pgrep -fl "obs-supervisor|watch_obs" || echo "Supervisor/watcher not running"
    pgrep -x OBS >/dev/null && echo "OBS: running" || echo "OBS: not running"
}

case "${1:-}" in
    install) install_service ;;
    uninstall) uninstall_service ;;
    status) status_service ;;
    logs) tail -f "$REPO/obs-watcher.log" ;;
    *) usage; exit 1 ;;
esac
