from __future__ import annotations

import statistics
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
    window = [
        candle
        for candle in candles
        if recommendation.decision_ts < candle.ts <= deadline
    ]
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
    round_trip_cost = (
        2
        * (recommendation.fee_bps + recommendation.slippage_bps)
        / 10_000
    )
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
