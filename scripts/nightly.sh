#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BIN="${QUANT_DESK_BIN:-$ROOT/.venv/bin/quant-desk}"
DAYS="${QUANT_DESK_REFRESH_DAYS:-30}"
CONTEXT="${QUANT_DESK_INGEST_CONTEXT:-1}"
NOTIFY="${QUANT_DESK_NOTIFY:-0}"
PAPER="${QUANT_DESK_PAPER:-1}"
DECISION="${QUANT_DESK_DECISION_TIME:-}"
CONFIG="${QUANT_DESK_CONFIG:-}"
US_OPEN_GUARD="${QUANT_DESK_US_OPEN_GUARD:-0}"

if [[ "$US_OPEN_GUARD" == "1" ]]; then
  ET_DOW="$(TZ=America/New_York date +%u)"
  ET_TIME="$(TZ=America/New_York date +%H:%M)"
  ET_MINUTES=$((10#${ET_TIME%%:*} * 60 + 10#${ET_TIME##*:}))
  if (( ET_DOW >= 6 )); then
    echo "$(date '+%Y-%m-%d %H:%M:%S %Z') skip: US market weekend"
    exit 0
  fi
  if (( ET_MINUTES < 565 || ET_MINUTES > 580 )); then
    echo "$(date '+%Y-%m-%d %H:%M:%S %Z') skip: US cash open guard (ET $ET_TIME)"
    exit 0
  fi
fi

if [[ -z "$DECISION" || "$DECISION" == "auto" ]]; then
  DECISION="$(date +%H:%M)"
fi

ARGS=(nightly --refresh-days "$DAYS" --decision-time "$DECISION")
if [[ -n "$CONFIG" ]]; then
  ARGS+=(--config "$CONFIG")
fi
if [[ "$CONTEXT" == "0" ]]; then
  ARGS+=(--no-context)
fi
if [[ "$PAPER" == "0" ]]; then
  ARGS+=(--no-paper)
fi
if [[ "$NOTIFY" == "1" ]]; then
  ARGS+=(--notify)
fi

echo "$(date '+%Y-%m-%d %H:%M:%S %Z') run: decision=$DECISION paper=$PAPER context=$CONTEXT notify=$NOTIFY config=${CONFIG:-default}"
exec "$BIN" "${ARGS[@]}"
