from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from quant_desk.signals import Signal

RESOLUTION_WEIGHTS: dict[str, float] = {"1d": 0.7, "4h": 0.3}


@dataclass(frozen=True, slots=True)
class RiskConfig:
    capital: float = 100000.0
    deployment_fraction: float = 0.05
    max_positions: int = 3
    max_asset_fraction: float = 0.15
    max_total_loss_fraction: float = 0.02
    min_expected_return: float = 0.005
    min_probability: float = 0.55
    atr_stop_multiple: float = 2.0
    min_stop_pct: float = 0.01
    max_stop_pct: float = 0.15

    def __post_init__(self) -> None:
        if self.capital <= 0:
            raise ValueError("capital must be positive")
        if not 0 < self.deployment_fraction <= 1:
            raise ValueError("deployment_fraction must be in (0, 1]")
        if self.max_positions <= 0:
            raise ValueError("max_positions must be positive")
        if not 0 < self.max_asset_fraction <= 1:
            raise ValueError("max_asset_fraction must be in (0, 1]")
        if not 0 < self.max_total_loss_fraction <= 1:
            raise ValueError("max_total_loss_fraction must be in (0, 1]")
        if self.min_expected_return < 0:
            raise ValueError("min_expected_return must be non-negative")
        if not 0.5 < self.min_probability < 1:
            raise ValueError("min_probability must be in (0.5, 1)")
        if self.atr_stop_multiple <= 0:
            raise ValueError("atr_stop_multiple must be positive")
        if not 0 < self.min_stop_pct <= self.max_stop_pct:
            raise ValueError("stop bounds are invalid")


@dataclass(frozen=True, slots=True)
class AggregateSignal:
    symbol: str
    expected_return: float
    probability_up: float
    atr_pct: float | None
    decision_ts: datetime
    resolutions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Recommendation:
    symbol: str
    side: str
    resolution: str
    decision_ts: datetime
    entry: float
    stop: float
    target: float
    stop_pct: float
    target_pct: float
    notional: float
    weight: float
    expected_return: float
    probability_up: float


def aggregate_signals(signals: Sequence[Signal]) -> list[AggregateSignal]:
    grouped: dict[str, list[Signal]] = defaultdict(list)
    for signal in signals:
        grouped[signal.symbol].append(signal)

    aggregates: list[AggregateSignal] = []
    for symbol, items in grouped.items():
        weighted = [
            (signal, RESOLUTION_WEIGHTS.get(signal.resolution, 1.0))
            for signal in items
        ]
        total_weight = sum(weight for _, weight in weighted)
        expected_return = sum(
            signal.expected_return * weight for signal, weight in weighted
        ) / total_weight
        probability_up = sum(
            signal.probability_up * weight for signal, weight in weighted
        ) / total_weight
        atr_values = [
            (signal.atr_pct, weight)
            for signal, weight in weighted
            if signal.atr_pct is not None
        ]
        atr_pct = (
            sum(value * weight for value, weight in atr_values)
            / sum(weight for _, weight in atr_values)
            if atr_values
            else None
        )
        aggregates.append(
            AggregateSignal(
                symbol=symbol,
                expected_return=expected_return,
                probability_up=probability_up,
                atr_pct=atr_pct,
                decision_ts=max(signal.decision_ts for signal in items),
                resolutions=tuple(sorted({signal.resolution for signal in items})),
            )
        )
    return aggregates


def _candidate_score(signal: AggregateSignal) -> float:
    conviction = abs(signal.probability_up - 0.5) * 2.0
    return abs(signal.expected_return) * (0.5 + conviction)


def _stop_pct(signal: AggregateSignal, config: RiskConfig) -> float:
    if signal.atr_pct is None:
        return config.min_stop_pct
    value = signal.atr_pct * config.atr_stop_multiple
    return min(max(value, config.min_stop_pct), config.max_stop_pct)


def build_recommendations(
    aggregates: Sequence[AggregateSignal],
    closes: Mapping[tuple[str, str], float],
    config: RiskConfig,
) -> list[Recommendation]:
    candidates: list[tuple[AggregateSignal, str]] = []
    for signal in aggregates:
        if (
            signal.expected_return >= config.min_expected_return
            and signal.probability_up >= config.min_probability
        ):
            candidates.append((signal, "long"))
        elif (
            signal.expected_return <= -config.min_expected_return
            and signal.probability_up <= 1.0 - config.min_probability
        ):
            candidates.append((signal, "short"))

    candidates.sort(key=lambda item: _candidate_score(item[0]), reverse=True)
    selected = candidates[: config.max_positions]
    if not selected:
        return []

    gross_budget = config.capital * config.deployment_fraction
    per_position = gross_budget / len(selected)
    per_asset_cap = config.capital * config.max_asset_fraction

    drafts: list[dict[str, object]] = []
    for signal, side in selected:
        entry = None
        resolution = None
        for candidate_resolution in ("1d", "4h", *signal.resolutions):
            entry = closes.get((signal.symbol, candidate_resolution))
            if entry is not None:
                resolution = candidate_resolution
                break
        if entry is None or resolution is None or entry <= 0:
            continue

        stop_pct = _stop_pct(signal, config)
        target_pct = max(abs(signal.expected_return), stop_pct * 2.0)
        notional = min(per_position, per_asset_cap)
        if side == "long":
            stop = entry * (1.0 - stop_pct)
            target = entry * (1.0 + target_pct)
        else:
            stop = entry * (1.0 + stop_pct)
            target = entry * (1.0 - target_pct)
        drafts.append(
            {
                "signal": signal,
                "side": side,
                "resolution": resolution,
                "entry": entry,
                "stop": stop,
                "target": target,
                "stop_pct": stop_pct,
                "target_pct": target_pct,
                "notional": notional,
            }
        )

    if not drafts:
        return []

    total_risk = sum(
        float(draft["notional"]) * float(draft["stop_pct"]) for draft in drafts
    )
    risk_budget = config.capital * config.max_total_loss_fraction
    if total_risk > risk_budget:
        scale = risk_budget / total_risk
        for draft in drafts:
            draft["notional"] = float(draft["notional"]) * scale

    recommendations: list[Recommendation] = []
    for draft in drafts:
        signal = draft["signal"]
        assert isinstance(signal, AggregateSignal)
        notional = float(draft["notional"])
        recommendations.append(
            Recommendation(
                symbol=signal.symbol,
                side=str(draft["side"]),
                resolution=str(draft["resolution"]),
                decision_ts=signal.decision_ts,
                entry=float(draft["entry"]),
                stop=float(draft["stop"]),
                target=float(draft["target"]),
                stop_pct=float(draft["stop_pct"]),
                target_pct=float(draft["target_pct"]),
                notional=notional,
                weight=notional / config.capital,
                expected_return=signal.expected_return,
                probability_up=signal.probability_up,
            )
        )
    recommendations.sort(key=lambda item: item.notional, reverse=True)
    return recommendations
