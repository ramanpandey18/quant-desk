from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from quant_desk.models import Candle, PaperRecommendation
from quant_desk.storage import Storage


@dataclass(frozen=True, slots=True)
class PaperOutcome:
    recommendation: PaperRecommendation
    exit_ts: datetime
    exit_price: float
    exit_reason: str
    gross_return: float
    realized_return: float
    r_multiple: float


@dataclass(frozen=True, slots=True)
class PaperStats:
    closed: int
    wins: int
    losses: int
    win_rate: float
    average_gross_return: float
    average_return: float
    total_r: float
    targets: int
    stops: int
    horizons: int


def evaluate_paper_recommendation(
    recommendation: PaperRecommendation,
    candles: list[Candle],
) -> PaperOutcome | None:
    if recommendation.exit_ts is not None:
        return None
    if not candles:
        return None
    deadline = recommendation.decision_ts + timedelta(days=recommendation.horizon_days)
    window = [candle for candle in candles if recommendation.decision_ts < candle.ts <= deadline]
    if not window:
        return None

    exit_ts: datetime | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    for candle in window:
        if recommendation.side == "long":
            if candle.low <= recommendation.stop:
                exit_ts, exit_price, exit_reason = candle.ts, recommendation.stop, "stop"
                break
            if candle.high >= recommendation.target:
                exit_ts, exit_price, exit_reason = candle.ts, recommendation.target, "target"
                break
        elif recommendation.side == "short":
            if candle.high >= recommendation.stop:
                exit_ts, exit_price, exit_reason = candle.ts, recommendation.stop, "stop"
                break
            if candle.low <= recommendation.target:
                exit_ts, exit_price, exit_reason = candle.ts, recommendation.target, "target"
                break
        else:
            raise ValueError(f"unsupported side: {recommendation.side}")

    if exit_ts is None and window[-1].ts < deadline:
        return None
    if exit_ts is None or exit_price is None or exit_reason is None:
        exit_ts = window[-1].ts
        exit_price = window[-1].close
        exit_reason = "horizon"

    if recommendation.side == "long":
        gross_return = exit_price / recommendation.entry - 1
    else:
        gross_return = 1 - exit_price / recommendation.entry
    round_trip_cost = 2 * (recommendation.fee_bps + recommendation.slippage_bps) / 10_000
    realized_return = gross_return - round_trip_cost
    r_multiple = realized_return / recommendation.stop_pct if recommendation.stop_pct else 0.0
    return PaperOutcome(
        recommendation=recommendation,
        exit_ts=exit_ts,
        exit_price=exit_price,
        exit_reason=exit_reason,
        gross_return=gross_return,
        realized_return=realized_return,
        r_multiple=r_multiple,
    )


def evaluate_open_recommendations(storage: Storage) -> tuple[list[PaperOutcome], int]:
    outcomes: list[PaperOutcome] = []
    skipped = 0
    candle_cache: dict[tuple[str, str], list[Candle]] = {}
    for recommendation in storage.read_paper_recommendations(open_only=True):
        key = (recommendation.symbol, recommendation.resolution)
        if key not in candle_cache:
            candle_cache[key] = storage.read_candles(*key)
        outcome = evaluate_paper_recommendation(recommendation, candle_cache[key])
        if outcome is None:
            skipped += 1
            continue
        storage.update_paper_outcome(
            recommendation,
            exit_ts=outcome.exit_ts,
            exit_price=outcome.exit_price,
            exit_reason=outcome.exit_reason,
            gross_return=outcome.gross_return,
            realized_return=outcome.realized_return,
            r_multiple=outcome.r_multiple,
        )
        outcomes.append(outcome)
    return outcomes, skipped


def summarize_paper(recommendations: list[PaperRecommendation]) -> PaperStats:
    closed = [item for item in recommendations if item.exit_ts is not None]
    if not closed:
        return PaperStats(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)
    gross_returns = [item.gross_return or 0.0 for item in closed]
    returns = [item.realized_return or 0.0 for item in closed]
    r_multiples = [item.r_multiple or 0.0 for item in closed]
    wins = sum(1 for value in returns if value > 0)
    return PaperStats(
        closed=len(closed),
        wins=wins,
        losses=len(closed) - wins,
        win_rate=wins / len(closed),
        average_gross_return=statistics.fmean(gross_returns),
        average_return=statistics.fmean(returns),
        total_r=sum(r_multiples),
        targets=sum(1 for item in closed if item.exit_reason == "target"),
        stops=sum(1 for item in closed if item.exit_reason == "stop"),
        horizons=sum(1 for item in closed if item.exit_reason == "horizon"),
    )


@dataclass(frozen=True, slots=True)
class PaperGroupStats:
    key: str
    trades: int
    wins: int
    win_rate: float
    average_return: float
    total_r: float


@dataclass(frozen=True, slots=True)
class CalibrationBucket:
    lower: float
    upper: float
    count: int
    predicted_up: float
    actual_up: float


@dataclass(frozen=True, slots=True)
class PaperReport:
    stats: PaperStats
    open_positions: int
    expectancy_r: float
    max_drawdown_r: float
    brier_score: float | None
    by_symbol: tuple[PaperGroupStats, ...]
    by_resolution: tuple[PaperGroupStats, ...]
    calibration: tuple[CalibrationBucket, ...]


def _actual_up(recommendation: PaperRecommendation) -> bool | None:
    if recommendation.gross_return is None:
        return None
    if recommendation.side == "long":
        return recommendation.gross_return > 0
    return recommendation.gross_return < 0


def _group_stats(
    closed: list[PaperRecommendation],
    key: Callable[[PaperRecommendation], str],
) -> tuple[PaperGroupStats, ...]:
    groups: dict[str, list[PaperRecommendation]] = defaultdict(list)
    for recommendation in closed:
        groups[key(recommendation)].append(recommendation)
    stats: list[PaperGroupStats] = []
    for name, items in sorted(groups.items()):
        returns = [item.realized_return or 0.0 for item in items]
        wins = sum(1 for value in returns if value > 0)
        stats.append(
            PaperGroupStats(
                key=name,
                trades=len(items),
                wins=wins,
                win_rate=wins / len(items),
                average_return=statistics.fmean(returns),
                total_r=sum(item.r_multiple or 0.0 for item in items),
            )
        )
    return tuple(stats)


def _max_drawdown_r(closed: list[PaperRecommendation]) -> float:
    ordered = sorted(
        closed,
        key=lambda item: item.exit_ts or item.decision_ts,
    )
    cumulative = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for recommendation in ordered:
        cumulative += recommendation.r_multiple or 0.0
        peak = max(peak, cumulative)
        max_drawdown = max(max_drawdown, peak - cumulative)
    return max_drawdown


def _calibration(
    closed: list[PaperRecommendation],
) -> tuple[tuple[CalibrationBucket, ...], float | None]:
    buckets: dict[float, list[PaperRecommendation]] = defaultdict(list)
    paired: list[tuple[float, bool]] = []
    for recommendation in closed:
        actual_up = _actual_up(recommendation)
        if actual_up is None:
            continue
        lower = min(math.floor(recommendation.probability_up * 10) / 10, 0.9)
        buckets[lower].append(recommendation)
        paired.append((recommendation.probability_up, actual_up))
    calibration = tuple(
        CalibrationBucket(
            lower=lower,
            upper=min(lower + 0.1, 1.0),
            count=len(items),
            predicted_up=statistics.fmean(item.probability_up for item in items),
            actual_up=statistics.fmean(float(bool(_actual_up(item))) for item in items),
        )
        for lower, items in sorted(buckets.items())
    )
    brier = (
        statistics.fmean((probability - float(actual)) ** 2 for probability, actual in paired)
        if paired
        else None
    )
    return calibration, brier


def build_paper_report(
    recommendations: list[PaperRecommendation],
) -> PaperReport:
    closed = [item for item in recommendations if item.exit_ts is not None]
    stats = summarize_paper(recommendations)
    calibration, brier = _calibration(closed)
    return PaperReport(
        stats=stats,
        open_positions=len(recommendations) - len(closed),
        expectancy_r=stats.total_r / stats.closed if stats.closed else 0.0,
        max_drawdown_r=_max_drawdown_r(closed),
        brier_score=brier,
        by_symbol=_group_stats(closed, lambda item: item.symbol),
        by_resolution=_group_stats(closed, lambda item: item.resolution),
        calibration=calibration,
    )
