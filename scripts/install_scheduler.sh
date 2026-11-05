#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UID_VALUE="$(id -u)"
LOG_DIR="$ROOT/data"
AGENTS_DIR="$HOME/Library/LaunchAgents"
DEFAULT_NOTIFY=0
if [[ -f "$ROOT/.env" ]] && grep -q '^QUANT_DESK_TELEGRAM_BOT_TOKEN=..' "$ROOT/.env" && grep -q '^QUANT_DESK_TELEGRAM_CHAT_ID=..' "$ROOT/.env"; then
  DEFAULT_NOTIFY=1
fi
NOTIFY="${QUANT_DESK_NOTIFY:-$DEFAULT_NOTIFY}"
mkdir -p "$AGENTS_DIR" "$LOG_DIR"

"$(command -v python3)" - "$ROOT" "$AGENTS_DIR" "$NOTIFY" "$HOME" <<'PY'
import plistlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
agents = Path(sys.argv[2])
notify = sys.argv[3]
home = sys.argv[4]

base_env = {
    "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    "HOME": home,
    "QUANT_DESK_NOTIFY": notify,
}

jobs = [
    {
        "Label": "com.quantdesk.morning",
        "StartCalendarInterval": {"Hour": 9, "Minute": 0},
        "EnvironmentVariables": {
            **base_env,
            "QUANT_DESK_DECISION_TIME": "09:00",
            "QUANT_DESK_PAPER": "0",
        },
        "StandardOutPath": str(root / "data" / "morning.log"),
        "StandardErrorPath": str(root / "data" / "morning.err.log"),
    },
    {
        "Label": "com.quantdesk.evening",
        "StartCalendarInterval": [
            {"Hour": 19, "Minute": 0},
            {"Hour": 20, "Minute": 0},
        ],
        "EnvironmentVariables": {
            **base_env,
            "QUANT_DESK_DECISION_TIME": "auto",
            "QUANT_DESK_PAPER": "1",
            "QUANT_DESK_US_OPEN_GUARD": "1",
        },
        "StandardOutPath": str(root / "data" / "evening.log"),
        "StandardErrorPath": str(root / "data" / "evening.err.log"),
    },
]

for job in jobs:
    payload = {
        "Label": job["Label"],
        "ProgramArguments": [str(root / "scripts" / "nightly.sh")],
        "WorkingDirectory": str(root),
        "StartCalendarInterval": job["StartCalendarInterval"],
        "RunAtLoad": False,
        "ProcessType": "Background",
        "StandardOutPath": job["StandardOutPath"],
        "StandardErrorPath": job["StandardErrorPath"],
        "EnvironmentVariables": job["EnvironmentVariables"],
    }
    path = agents / f"{job['Label']}.plist"
    with path.open("wb") as handle:
        plistlib.dump(payload, handle)
    print(path)
PY

for LABEL in com.quantdesk.nightly com.quantdesk.morning com.quantdesk.evening; do
  PLIST="$AGENTS_DIR/$LABEL.plist"
  launchctl bootout "gui/$UID_VALUE" "$PLIST" 2>/dev/null || true
  if [[ "$LABEL" == "com.quantdesk.nightly" ]]; then
    rm -f "$PLIST"
    continue
  fi
  launchctl bootstrap "gui/$UID_VALUE" "$PLIST"
  launchctl enable "gui/$UID_VALUE/$LABEL"
  echo "installed $PLIST"
done

echo "schedule:"
echo "  09:00 IST daily -> decision 09:00, decision log only (no paper entries)"
echo "  19:00/20:00 IST -> US cash open guard (09:30 ET), decision time auto, paper entries saved"
echo "logs: $LOG_DIR/morning.log, $LOG_DIR/evening.log"
