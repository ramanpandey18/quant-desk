#!/usr/bin/env bash
set -euo pipefail

UID_VALUE="$(id -u)"
for LABEL in com.quantdesk.morning com.quantdesk.evening com.quantdesk.nightly; do
  PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
  launchctl bootout "gui/$UID_VALUE" "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  echo "removed $PLIST"
done
