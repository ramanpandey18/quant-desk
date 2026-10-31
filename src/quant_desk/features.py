from __future__ import annotations

import logging
import math
import statistics
from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from quant_desk.constants import RESOLUTION_SECONDS, VENUE
from quant_desk.models import (
    Candle,
    ContextPoint,
    FeatureValue,
    FundingRate,
    LabelValue,
    OpenInterest,
    utc_now,
)
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)

DEFAULT_HORIZONS = (1, 3, 7)

CONTEXT_SERIES: dict[str, str] = {
    "dxy": "fred:DTWEXBGS",
    "real_yield_10y": "fred:DFII10",
    "vix": "fred:VIXCLS",
    "spx": "fred:SP500",
    "credit_spread": "fred:BAMLH0A0HYM2",
    "fear_greed": "fear_greed",
}


@dataclass(frozen=True, slots=True)
class FeatureBuildResult:
    symbol: str
    resolution: str
    features: int
    labels: int
    status: str
    error: str | None = None


class ContextStore:
    def __init__(self, series: dict[str, Sequence[ContextPoint]]) -> None:
        self._dates: dict[str, list[date]] = {}
        self._values: dict[str, list[float]] = {}
        for series_id, points in series.items():
            ordered = sorted(points, key=lambda point: point.observation_date)
            self._dates[series_id] = [point.observation_date for point in ordered]
            self._values[series_id] = [point.value for point in ordered]

    @classmethod
    def from_storage(cls, storage: Storage) -> ContextStore:
        series_ids = set(CONTEXT_SERIES.values())
        return cls({series_id: storage.read_context_series(series_id) for series_id in series_ids})

    def value(self, series_id: str, target_date: date) -> float | None:
        dates = self._dates.get(series_id)
        if not dates:
            return None
        index = bisect_right(dates, target_date) - 1
        if index < 0:
            return None
        return self._values[series_id][index]


def _log_return(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or current <= 0 or previous <= 0:
        return None
    return math.log(current / previous)


def _pct_change(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or previous == 0:
        return None
    return current / previous - 1.0


def _ema(values: Sequence[float], span: int) -> list[float]:
    alpha = 2.0 / (span + 1.0)
    output: list[float] = []
    previous: float | None = None
    for value in values:
        previous = value if previous is None else alpha * value + (1.0 - alpha) * previous
        output.append(previous)
    return output


def _true_ranges(candles: Sequence[Candle]) -> list[float]:
    output: list[float] = []
    previous_close: float | None = None
    for candle in candles:
        if previous_close is None:
            value = candle.high - candle.low
        else:
            value = max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close),
            )
        output.append(value)
        previous_close = candle.close
    return output


def _rolling_stats(
    values: Sequence[float | None],
    window: int,
    *,
    min_periods: int = 1,
) -> tuple[list[float | None], list[float | None]]:
    means: list[float | None] = [None] * len(values)
    stds: list[float | None] = [None] * len(values)
    recent: deque[float] = deque()

    for index, value in enumerate(values):
        if value is not None and math.isfinite(value):
            recent.append(value)
            while len(recent) > window:
                recent.popleft()
        if len(recent) >= min_periods:
            means[index] = sum(recent) / len(recent)
            if len(recent) > 1:
                stds[index] = statistics.pstdev(recent)
    return means, stds


def _rolling_positive_ratio(values: Sequence[float | None], window: int) -> list[float | None]:
    output: list[float | None] = [None] * len(values)
    recent: deque[float] = deque()

    for index, value in enumerate(values):
        if value is not None and math.isfinite(value):
            recent.append(value)
            while len(recent) > window:
                recent.popleft()
        if recent:
            output[index] = sum(1 for item in recent if item > 0) / len(recent)
    return output


def _rolling_max(values: Sequence[float], window: int) -> list[float]:
    output: list[float] = []
    recent: deque[float] = deque(maxlen=window)
    for value in values:
        recent.append(value)
        output.append(max(recent))
    return output


def _asof_values(
    timestamps: Sequence[datetime],
    values: Sequence[float],
    query: Sequence[datetime],
) -> list[float | None]:
    output: list[float | None] = [None] * len(query)
    cursor = -1
    for index, ts in enumerate(query):
        while cursor + 1 < len(timestamps) and timestamps[cursor + 1] <= ts:
            cursor += 1
        if cursor >= 0:
            output[index] = values[cursor]
    return output


def _lagged_pct(values: Sequence[float | None], index: int, offset: int) -> float | None:
    if index < offset:
        return None
    return _pct_change(values[index], values[index - offset])


def _lagged_log_return(values: Sequence[float], index: int, offset: int) -> float | None:
    if index < offset:
        return None
    return _log_return(values[index], values[index - offset])


def _context_features(context: ContextStore, target_date: date) -> dict[str, float | None]:
    def value(name: str, lag_days: int = 0) -> float | None:
        return context.value(CONTEXT_SERIES[name], target_date - timedelta(days=lag_days))

    dxy = value("dxy")
    dxy_previous = value("dxy", 5)
    real_yield = value("real_yield_10y")
    real_yield_previous = value("real_yield_10y", 5)
    vix = value("vix")
    vix_previous = value("vix", 5)
    spx = value("spx")
    spx_previous = value("spx", 5)
    credit = value("credit_spread")
    credit_previous = value("credit_spread", 5)
    fear_greed = value("fear_greed")
    fear_greed_previous = value("fear_greed", 7)

    return {
        "dxy": dxy,
        "dxy_change_5d": _pct_change(dxy, dxy_previous),
        "real_yield_10y": real_yield,
        "real_yield_change_5d": (
            real_yield - real_yield_previous
            if real_yield is not None and real_yield_previous is not None
            else None
        ),
        "vix": vix,
        "vix_change_5d": _pct_change(vix, vix_previous),
        "spx_ret_5d": _pct_change(spx, spx_previous),
        "credit_spread": credit,
        "credit_spread_change_5d": (
            credit - credit_previous
            if credit is not None and credit_previous is not None
            else None
        ),
        "fear_greed": fear_greed,
        "fear_greed_change_7d": (
            fear_greed - fear_greed_previous
            if fear_greed is not None and fear_greed_previous is not None
            else None
        ),
    }


def _forward_labels(
    candles: Sequence[Candle],
    *,
    symbol: str,
    resolution: str,
    horizons: Sequence[int],
    computed_at: datetime,
) -> list[LabelValue]:
    timestamps = [candle.ts for candle in candles]
    closes = [candle.close for candle in candles]
    step = timedelta(seconds=RESOLUTION_SECONDS[resolution])
    labels: list[LabelValue] = []

    for index, candle in enumerate(candles):
        for horizon in horizons:
            target = candle.ts + timedelta(days=horizon)
            future_index = bisect_left(timestamps, target)
            if future_index >= len(timestamps):
                continue
            if timestamps[future_index] - target > step:
                continue
            forward_return = _log_return(closes[future_index], closes[index])
            if forward_return is None:
                continue
            labels.append(
                LabelValue(
                    symbol=symbol,
                    resolution=resolution,
                    ts=candle.ts,
                    horizon_days=horizon,
                    forward_return=forward_return,
                    computed_at=computed_at,
                )
            )
    return labels


def compute_series_features(
    *,
    symbol: str,
    resolution: str,
    candles: Sequence[Candle],
    funding: Sequence[FundingRate],
    open_interest: Sequence[OpenInterest],
    context: ContextStore | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> tuple[list[FeatureValue], list[LabelValue]]:
    if resolution not in RESOLUTION_SECONDS:
        raise ValueError(f"unsupported resolution: {resolution}")
    if not candles:
        return [], []

    ordered = sorted(candles, key=lambda candle: candle.ts)
    step_seconds = RESOLUTION_SECONDS[resolution]
    bars_per_day = max(1, int(86400 / step_seconds))
    bars_per_year = 365.25 * 86400 / step_seconds
    annualization = math.sqrt(bars_per_year)
    computed_at = utc_now()

    times = [candle.ts for candle in ordered]
    closes = [candle.close for candle in ordered]
    highs = [candle.high for candle in ordered]
    lows = [candle.low for candle in ordered]
    volumes = [math.log1p(max(candle.volume, 0.0)) for candle in ordered]
    log_returns: list[float | None] = [None]
    log_returns.extend(
        _log_return(closes[index], closes[index - 1]) for index in range(1, len(closes))
    )

    ema20 = _ema(closes, 20)
    ema50 = _ema(closes, 50)
    atr_mean, _ = _rolling_stats(_true_ranges(ordered), 14, min_periods=14)
    _, vol7_std = _rolling_stats(log_returns, 7 * bars_per_day, min_periods=2)
    _, vol30_std = _rolling_stats(log_returns, 30 * bars_per_day, min_periods=2)
    volume_mean, volume_std = _rolling_stats(
        volumes,
        30 * bars_per_day,
        min_periods=2,
    )
    drawdown_peak = _rolling_max(closes, 30 * bars_per_day)

    funding_ts = [rate.ts for rate in funding]
    funding_values = [rate.funding_rate for rate in funding]
    funding_aligned = _asof_values(funding_ts, funding_values, times)
    funding_mean3, _ = _rolling_stats(funding_aligned, 3 * bars_per_day)
    funding_mean7, _ = _rolling_stats(funding_aligned, 7 * bars_per_day)
    funding_mean30, funding_std30 = _rolling_stats(
        funding_aligned,
        30 * bars_per_day,
        min_periods=2,
    )
    funding_positive = _rolling_positive_ratio(funding_aligned, 7 * bars_per_day)

    oi_ts = [point.ts for point in open_interest]
    oi_values = [point.close for point in open_interest]
    oi_aligned = _asof_values(oi_ts, oi_values, times)
    oi_mean30, oi_std30 = _rolling_stats(oi_aligned, 30 * bars_per_day, min_periods=2)

    features: list[FeatureValue] = []

    def add(name: str, value: float | None) -> None:
        if value is None or not math.isfinite(value):
            return
        features.append(
            FeatureValue(
                symbol=symbol,
                resolution=resolution,
                ts=times[index],
                feature=name,
                value=value,
                computed_at=computed_at,
            )
        )

    for index, candle in enumerate(ordered):
        add("ret_1d", _lagged_log_return(closes, index, bars_per_day))
        add("ret_3d", _lagged_log_return(closes, index, 3 * bars_per_day))
        add("ret_7d", _lagged_log_return(closes, index, 7 * bars_per_day))
        add("ema_gap_20", closes[index] / ema20[index] - 1.0)
        add("ema_gap_50", closes[index] / ema50[index] - 1.0)
        add("ema_trend_20_50", ema20[index] / ema50[index] - 1.0)
        add("atr_pct_14", atr_mean[index] / closes[index] if atr_mean[index] else None)
        add("vol_7d", vol7_std[index] * annualization if vol7_std[index] is not None else None)
        add("vol_30d", vol30_std[index] * annualization if vol30_std[index] is not None else None)
        add(
            "volume_z_30d",
            (
                (volumes[index] - volume_mean[index]) / volume_std[index]
                if volume_mean[index] is not None and volume_std[index] not in (None, 0)
                else None
            ),
        )
        add("range_pct", (highs[index] - lows[index]) / closes[index])
        add("drawdown_30d", closes[index] / drawdown_peak[index] - 1.0)

        funding_rate = funding_aligned[index]
        add("funding_rate", funding_rate)
        add("funding_mean_3d", funding_mean3[index])
        add("funding_mean_7d", funding_mean7[index])
        add(
            "funding_z_30d",
            (
                (funding_rate - funding_mean30[index]) / funding_std30[index]
                if funding_rate is not None
                and funding_mean30[index] is not None
                and funding_std30[index] not in (None, 0)
                else None
            ),
        )
        add("funding_positive_ratio_7d", funding_positive[index])

        oi = oi_aligned[index]
        oi_change_1d = _lagged_pct(oi_aligned, index, bars_per_day)
        oi_change_3d = _lagged_pct(oi_aligned, index, 3 * bars_per_day)
        ret_3d = _lagged_log_return(closes, index, 3 * bars_per_day)
        add("oi", oi)
        add("oi_change_1d", oi_change_1d)
        add("oi_change_3d", oi_change_3d)
        add("oi_change_7d", _lagged_pct(oi_aligned, index, 7 * bars_per_day))
        add(
            "oi_z_30d",
            (
                (oi - oi_mean30[index]) / oi_std30[index]
                if oi is not None
                and oi_mean30[index] is not None
                and oi_std30[index] not in (None, 0)
                else None
            ),
        )
        add("oi_flush_1d", min(oi_change_1d, 0.0) if oi_change_1d is not None else None)
        add("oi_build_1d", max(oi_change_1d, 0.0) if oi_change_1d is not None else None)
        add(
            "oi_price_divergence_3d",
            (
                oi_change_3d - ret_3d
                if oi_change_3d is not None and ret_3d is not None
                else None
            ),
        )

        if context is not None:
            context_date = (candle.ts - timedelta(days=1)).date()
            for name, value in _context_features(context, context_date).items():
                add(name, value)

    labels = _forward_labels(
        ordered,
        symbol=symbol,
        resolution=resolution,
        horizons=horizons,
        computed_at=computed_at,
    )
    return features, labels


class FeatureBuilder:
    def __init__(
        self,
        storage: Storage,
        *,
        horizons: Sequence[int] = DEFAULT_HORIZONS,
    ) -> None:
        if not horizons or any(horizon <= 0 for horizon in horizons):
            raise ValueError("horizons must be positive")
        self.storage = storage
        self.horizons = tuple(dict.fromkeys(horizons))
        self.context = ContextStore.from_storage(storage)

    def build(
        self,
        *,
        symbols: Sequence[str],
        resolutions: Sequence[str],
    ) -> list[FeatureBuildResult]:
        unknown = sorted(set(resolutions) - RESOLUTION_SECONDS.keys())
        if unknown:
            raise ValueError(f"unsupported resolutions: {unknown}")

        results: list[FeatureBuildResult] = []
        for symbol in dict.fromkeys(symbols):
            for resolution in dict.fromkeys(resolutions):
                candles = self.storage.read_candles(symbol, resolution, venue=VENUE)
                if not candles:
                    results.append(
                        FeatureBuildResult(
                            symbol=symbol,
                            resolution=resolution,
                            features=0,
                            labels=0,
                            status="empty",
                            error="no candles",
                        )
                    )
                    continue

                run_id = self.storage.start_ingest_run(
                    dataset="features",
                    symbol=symbol,
                    resolution=resolution,
                    start_ts=candles[0].ts,
                    end_ts=candles[-1].ts,
                )
                try:
                    funding = self.storage.read_funding_rates(symbol, resolution, venue=VENUE)
                    open_interest = self.storage.read_open_interest(
                        symbol,
                        resolution,
                        venue=VENUE,
                    )
                    features, labels = compute_series_features(
                        symbol=symbol,
                        resolution=resolution,
                        candles=candles,
                        funding=funding,
                        open_interest=open_interest,
                        context=self.context,
                        horizons=self.horizons,
                    )
                    written_features = self.storage.upsert_features(features)
                    written_labels = self.storage.upsert_labels(labels)
                    self.storage.finish_ingest_run(
                        run_id,
                        rows_written=written_features + written_labels,
                        status="success",
                    )
                    logger.info(
                        "%s %s: %d features, %d labels",
                        symbol,
                        resolution,
                        written_features,
                        written_labels,
                    )
                    results.append(
                        FeatureBuildResult(
                            symbol=symbol,
                            resolution=resolution,
                            features=written_features,
                            labels=written_labels,
                            status="success",
                        )
                    )
                except Exception as exc:
                    self.storage.finish_ingest_run(
                        run_id,
                        rows_written=0,
                        status="failed",
                        error=str(exc),
                    )
                    logger.exception("feature build failed for %s %s", symbol, resolution)
                    results.append(
                        FeatureBuildResult(
                            symbol=symbol,
                            resolution=resolution,
                            features=0,
                            labels=0,
                            status="failed",
                            error=str(exc),
                        )
                    )
        return results
