#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BIN="${QUANT_DESK_BIN:-$ROOT/.venv/bin/quant-desk}"
DAYS="${QUANT_DESK_REFRESH_DAYS:-30}"
CONTEXT="${QUANT_DESK_INGEST_CONTEXT:-1}"
NOTIFY="${QUANT_DESK_NOTIFY:-0}"

ARGS=(nightly --refresh-days "$DAYS")
if [[ "$CONTEXT" == "0" ]]; then
  ARGS+=(--no-context)
fi
if [[ "$NOTIFY" == "1" ]]; then
  ARGS+=(--notify)
fi

exec "$BIN" "${ARGS[@]}"
