#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL="com.quantdesk.nightly"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
UID_VALUE="$(id -u)"
LOG_DIR="$ROOT/data"
DEFAULT_NOTIFY=0
if [[ -f "$ROOT/.env" ]] && grep -q '^QUANT_DESK_TELEGRAM_BOT_TOKEN=..' "$ROOT/.env" && grep -q '^QUANT_DESK_TELEGRAM_CHAT_ID=..' "$ROOT/.env"; then
  DEFAULT_NOTIFY=1
fi
NOTIFY="${QUANT_DESK_NOTIFY:-$DEFAULT_NOTIFY}"
mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR"

"$(command -v python3)" - "$ROOT" "$PLIST" "$NOTIFY" "$HOME" <<'PY'
import plistlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
plist_path = Path(sys.argv[2])
notify = sys.argv[3]
home = sys.argv[4]
payload = {
    "Label": "com.quantdesk.nightly",
    "ProgramArguments": [str(root / "scripts" / "nightly.sh")],
    "WorkingDirectory": str(root),
    "StartCalendarInterval": {"Hour": 21, "Minute": 0},
    "RunAtLoad": False,
    "ProcessType": "Background",
    "StandardOutPath": str(root / "data" / "nightly.log"),
    "StandardErrorPath": str(root / "data" / "nightly.err.log"),
    "EnvironmentVariables": {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": home,
        "QUANT_DESK_NOTIFY": notify,
    },
}
with plist_path.open("wb") as handle:
    plistlib.dump(payload, handle)
PY

launchctl bootout "gui/$UID_VALUE" "$PLIST" 2>/dev/null || true
launchctl bootstrap "gui/$UID_VALUE" "$PLIST"
launchctl enable "gui/$UID_VALUE/$LABEL"
echo "installed $PLIST"
echo "schedule: 21:00 local time (15:30 UTC on IST machines)"
echo "logs: $LOG_DIR/nightly.log and $LOG_DIR/nightly.err.log"
