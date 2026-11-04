#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BIN="${QUANT_DESK_BIN:-$ROOT/.venv/bin/quant-desk}"
PYTHON="${QUANT_DESK_PYTHON:-$ROOT/.venv/bin/python}"
DAYS="${QUANT_DESK_REFRESH_DAYS:-30}"

START="$(
  QUANT_DESK_REFRESH_DAYS="$DAYS" "$PYTHON" -c \
    'import os; from datetime import UTC, datetime, timedelta; print((datetime.now(UTC) - timedelta(days=int(os.environ["QUANT_DESK_REFRESH_DAYS"]))).isoformat())'
)"

echo "[nightly] refresh window starts at $START"
"$BIN" backfill --start "$START"
"$BIN" derivatives --start "$START"

if [[ "${QUANT_DESK_INGEST_CONTEXT:-1}" == "1" ]]; then
  "$BIN" context all
fi

"$BIN" features
"$BIN" paper evaluate

if [[ "${QUANT_DESK_NOTIFY:-0}" == "1" ]]; then
  "$BIN" recommend --save --notify
else
  "$BIN" recommend --save
fi
