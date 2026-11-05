from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from quant_desk.constants import RESOLUTION_SECONDS
from quant_desk.models import Candle

SMA_FIELDS = (
    "sma_50",
    "sma_200",
    "price_vs_sma_50",
    "price_vs_sma_200",
    "sma_trend_50_200",
)


@dataclass(frozen=True, slots=True)
class MovingAverageSnapshot:
    symbol: str
    resolution: str
    as_of: datetime
    bar_ts: datetime
    price: float
    sma_50: float | None
    sma_200: float | None
    price_vs_sma_50: float | None
    price_vs_sma_200: float | None
    sma_trend_50_200: float | None

    @property
    def cross(self) -> str | None:
        if self.sma_trend_50_200 is None:
            return None
        if self.sma_trend_50_200 > 0:
            return "golden"
        if self.sma_trend_50_200 < 0:
            return "death"
        return "flat"

    def technicals(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in SMA_FIELDS}


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def moving_average_snapshot(
    candles: Sequence[Candle],
    *,
    symbol: str,
    resolution: str = "1d",
    as_of: datetime,
    short_window: int = 50,
    long_window: int = 200,
) -> MovingAverageSnapshot | None:
    if short_window <= 0 or long_window <= 0:
        raise ValueError("moving-average windows must be positive")
    if short_window > long_window:
        raise ValueError("short window must not exceed long window")

    cutoff = _utc(as_of)
    step = timedelta(seconds=RESOLUTION_SECONDS[resolution])
    closed = [
        candle
        for candle in sorted(candles, key=lambda item: item.ts)
        if _utc(candle.ts) + step <= cutoff
    ]
    if not closed:
        return None

    closes = [candle.close for candle in closed]
    price = closes[-1]
    short_average = (
        statistics.fmean(closes[-short_window:]) if len(closes) >= short_window else None
    )
    long_average = (
        statistics.fmean(closes[-long_window:]) if len(closes) >= long_window else None
    )
    return MovingAverageSnapshot(
        symbol=symbol,
        resolution=resolution,
        as_of=cutoff,
        bar_ts=_utc(closed[-1].ts),
        price=price,
        sma_50=short_average,
        sma_200=long_average,
        price_vs_sma_50=(
            price / short_average - 1.0 if short_average not in (None, 0.0) else None
        ),
        price_vs_sma_200=(
            price / long_average - 1.0 if long_average not in (None, 0.0) else None
        ),
        sma_trend_50_200=(
            short_average / long_average - 1.0
            if short_average is not None and long_average not in (None, 0.0)
            else None
        ),
    )
