from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from itertools import pairwise

from quant_desk.constants import RESOLUTION_SECONDS, VENUE
from quant_desk.models import Candle, FundingRate, OpenInterest, QualityIssue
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


def _timestamp_issues(
    timestamps: Sequence[datetime],
    *,
    symbol: str,
    resolution: str,
    max_gap_reports: int = 25,
) -> list[QualityIssue]:
    step_seconds = RESOLUTION_SECONDS[resolution]
    step = timedelta(seconds=step_seconds)
    ordered = sorted(timestamps)
    issues: list[QualityIssue] = []

    seen: set[datetime] = set()
    for ts in ordered:
        if ts in seen:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="duplicate_timestamp",
                    severity="error",
                    details=f"duplicate timestamp at {ts.isoformat()}",
                    ts=ts,
                )
            )
        seen.add(ts)

        if int(ts.timestamp()) % step_seconds != 0:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="misaligned_timestamp",
                    severity="warning",
                    details=f"{ts.isoformat()} is not aligned to {resolution}",
                    ts=ts,
                )
            )

    gap_reports = 0
    for previous, current in pairwise(ordered):
        delta = current - previous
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
                        f"{missing} missing bars between {previous.isoformat()} "
                        f"and {current.isoformat()}"
                    ),
                    ts=current,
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


def check_funding_rates(
    rates: Sequence[FundingRate],
    *,
    symbol: str | None = None,
    resolution: str | None = None,
    max_gap_reports: int = 25,
) -> list[QualityIssue]:
    if not rates:
        return [
            QualityIssue(
                symbol=symbol or "",
                resolution=resolution or "",
                issue_type="empty_dataset",
                severity="error",
                details="no funding rates found",
            )
        ]

    ordered = sorted(rates, key=lambda rate: rate.ts)
    symbol = symbol or ordered[0].symbol
    resolution = resolution or ordered[0].resolution
    issues = _timestamp_issues(
        [rate.ts for rate in ordered],
        symbol=symbol,
        resolution=resolution,
        max_gap_reports=max_gap_reports,
    )

    for rate in ordered:
        if not math.isfinite(rate.funding_rate):
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_funding_rate",
                    severity="error",
                    details=f"non-finite funding rate at {rate.ts.isoformat()}",
                    ts=rate.ts,
                )
            )
    return issues


def check_open_interest(
    points: Sequence[OpenInterest],
    *,
    symbol: str | None = None,
    resolution: str | None = None,
    max_gap_reports: int = 25,
) -> list[QualityIssue]:
    if not points:
        return [
            QualityIssue(
                symbol=symbol or "",
                resolution=resolution or "",
                issue_type="empty_dataset",
                severity="error",
                details="no open interest found",
            )
        ]

    ordered = sorted(points, key=lambda point: point.ts)
    symbol = symbol or ordered[0].symbol
    resolution = resolution or ordered[0].resolution
    issues = _timestamp_issues(
        [point.ts for point in ordered],
        symbol=symbol,
        resolution=resolution,
        max_gap_reports=max_gap_reports,
    )

    for point in ordered:
        values = (point.open, point.high, point.low, point.close)
        if any(not math.isfinite(value) or value < 0 for value in values):
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_open_interest",
                    severity="error",
                    details=f"non-finite or negative OI at {point.ts.isoformat()}",
                    ts=point.ts,
                )
            )
        elif point.high < max(point.open, point.close, point.low) - 1e-9:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_high",
                    severity="error",
                    details=f"high below open/close/low at {point.ts.isoformat()}",
                    ts=point.ts,
                )
            )
        elif point.low > min(point.open, point.close, point.high) + 1e-9:
            issues.append(
                QualityIssue(
                    symbol=symbol,
                    resolution=resolution,
                    issue_type="invalid_low",
                    severity="error",
                    details=f"low above open/close/high at {point.ts.isoformat()}",
                    ts=point.ts,
                )
            )
    return issues


def check_storage_derivatives(
    storage: Storage,
    *,
    symbols: Sequence[str],
    resolutions: Sequence[str],
    venue: str = VENUE,
) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for symbol in symbols:
        for resolution in resolutions:
            issues.extend(
                check_funding_rates(
                    storage.read_funding_rates(symbol, resolution, venue=venue),
                    symbol=symbol,
                    resolution=resolution,
                )
            )
            issues.extend(
                check_open_interest(
                    storage.read_open_interest(symbol, resolution, venue=venue),
                    symbol=symbol,
                    resolution=resolution,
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
