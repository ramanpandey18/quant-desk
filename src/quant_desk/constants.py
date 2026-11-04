from __future__ import annotations

VENUE = "delta_india"
SOURCE = "delta_india_public_api"

RESOLUTION_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 5 * 60,
    "15m": 15 * 60,
    "1h": 60 * 60,
    "4h": 4 * 60 * 60,
    "1d": 24 * 60 * 60,
}

SUPPORTED_RESOLUTIONS: frozenset[str] = frozenset(RESOLUTION_SECONDS)

DEFAULT_PAPER_FEE_BPS = 5.0
DEFAULT_PAPER_SLIPPAGE_BPS = 3.0
