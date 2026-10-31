from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import timedelta
from itertools import pairwise

from quant_desk.constants import RESOLUTION_SECONDS, VENUE
from quant_desk.models import Candle, QualityIssue
from quant_desk.storage import Storage


def check_candles(
    candles: Sequence[Candle],
    *,
    max_gap_reports: int = 25,
) -> list[QualityIssue]:
    if not candles:
        return [
            QualityIssue(
                symbol="",
                resolution="",
                issue_type="empty_dataset",
                severity="error",
                details="no candles found",
            )
        ]

    ordered = sorted(candles, key=lambda candle: candle.ts)
    symbol = ordered[0].symbol
    resolution = ordered[0].resolution
    step_seconds = RESOLUTION_SECONDS[resolution]
    step = timedelta(seconds=step_seconds)
    issues: list[QualityIssue] = []

    seen: dict[object, Candle] = {}
    for candle in ordered:
        if candle.ts in seen:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="duplicate_timestamp",
                    severity="error",
                    details=f"duplicate candle at {candle.ts.isoformat()}",
                    ts=candle.ts,
                )
            )
        seen[candle.ts] = candle

        if int(candle.ts.timestamp()) % step_seconds != 0:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="misaligned_timestamp",
                    severity="warning",
                    details=f"{candle.ts.isoformat()} is not aligned to {resolution}",
                    ts=candle.ts,
                )
            )

        prices = (candle.open, candle.high, candle.low, candle.close)
        if any(not math.isfinite(price) or price <= 0 for price in prices):
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_price",
                    severity="error",
                    details=f"non-finite or non-positive OHLC at {candle.ts.isoformat()}",
                    ts=candle.ts,
                )
            )
        elif candle.high < max(candle.open, candle.close, candle.low) - 1e-9:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_high",
                    severity="error",
                    details=f"high below open/close/low at {candle.ts.isoformat()}",
                    ts=candle.ts,
                )
            )
        elif candle.low > min(candle.open, candle.close, candle.high) + 1e-9:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_low",
                    severity="error",
                    details=f"low above open/close/high at {candle.ts.isoformat()}",
                    ts=candle.ts,
                )
            )

        if not math.isfinite(candle.volume) or candle.volume < 0:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_volume",
                    severity="error",
                    details=f"negative or non-finite volume at {candle.ts.isoformat()}",
                    ts=candle.ts,
                )
            )

    gap_reports = 0
    for previous, current in pairwise(ordered):
        delta = current.ts - previous.ts
        if delta <= step:
            continue
        missing = max(int(delta.total_seconds() // step_seconds) - 1, 0)
        if missing == 0:
            continue
        gap_reports += 1
        if gap_reports <= max_gap_reports:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="missing_bars",
                    severity="warning",
                    details=(
                        f"{missing} missing bars between {previous.ts.isoformat()} "
                        f"and {current.ts.isoformat()}"
                    ),
                    ts=current.ts,
                )
            )

    if gap_reports > max_gap_reports:
        issues.append(
            QualityIssue(
                symbol=symbol,
                resolution=resolution,
                issue_type="missing_bars_truncated",
                severity="warning",
                details=f"{gap_reports - max_gap_reports} additional gaps not listed",
            )
        )

    return issues


def check_storage(
    storage: Storage,
    *,
    symbols: Sequence[str],
    resolutions: Sequence[str],
    venue: str = VENUE,
) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for symbol in symbols:
        for resolution in resolutions:
            candles = storage.read_candles(symbol, resolution, venue=venue)
            if not candles:
                issues.append(
                    QualityIssue(
                        symbol=symbol,
                        resolution=resolution,
                        issue_type="empty_dataset",
                        severity="error",
                        details="no candles found",
                    )
                )
                continue
            issues.extend(check_candles(candles))
    return issues
