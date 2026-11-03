from __future__ import annotations

from datetime import UTC, datetime

import pytest

from quant_desk.portfolio import (
    AggregateSignal,
    RiskConfig,
    aggregate_signals,
    build_recommendations,
)
from quant_desk.signals import Signal

NOW = datetime(2026, 1, 1, 15, 30, tzinfo=UTC)


def _signal(
    resolution: str,
    expected_return: float,
    probability_up: float,
    *,
    atr_pct: float | None = 0.02,
) -> Signal:
    return Signal(
        symbol="BTCUSD",
        resolution=resolution,
        decision_ts=NOW,
        horizon_days=7,
        expected_return=expected_return,
        probability_up=probability_up,
        atr_pct=atr_pct,
        train_rows=1000,
    )


def _aggregate(
    expected_return: float,
    probability_up: float,
    *,
    atr_pct: float | None = 0.02,
) -> AggregateSignal:
    return AggregateSignal(
        symbol="BTCUSD",
        expected_return=expected_return,
        probability_up=probability_up,
        atr_pct=atr_pct,
        decision_ts=NOW,
        resolutions=("1d", "4h"),
    )


def test_aggregate_signals_uses_resolution_weights() -> None:
    [aggregate] = aggregate_signals(
        [
            _signal("1d", 0.02, 0.60),
            _signal("4h", 0.01, 0.50),
        ]
    )

    assert aggregate.expected_return == pytest.approx(0.017)
    assert aggregate.probability_up == pytest.approx(0.57)
    assert aggregate.resolutions == ("1d", "4h")


def test_build_long_recommendation() -> None:
    recommendations = build_recommendations(
        [_aggregate(0.02, 0.60)],
        {("BTCUSD", "1d"): 100.0},
        RiskConfig(),
    )

    [recommendation] = recommendations
    assert recommendation.side == "long"
    assert recommendation.entry == 100.0
    assert recommendation.stop == pytest.approx(96.0)
    assert recommendation.target == pytest.approx(108.0)
    assert recommendation.notional == pytest.approx(5000.0)
    assert recommendation.weight == pytest.approx(0.05)


def test_build_short_recommendation() -> None:
    recommendations = build_recommendations(
        [_aggregate(-0.02, 0.40)],
        {("BTCUSD", "1d"): 100.0},
        RiskConfig(),
    )

    [recommendation] = recommendations
    assert recommendation.side == "short"
    assert recommendation.stop == pytest.approx(104.0)
    assert recommendation.target == pytest.approx(92.0)


def test_risk_budget_scales_notional() -> None:
    config = RiskConfig(
        capital=100000.0,
        deployment_fraction=0.5,
        max_asset_fraction=1.0,
        max_total_loss_fraction=0.001,
    )
    [recommendation] = build_recommendations(
        [_aggregate(0.02, 0.60)],
        {("BTCUSD", "1d"): 100.0},
        config,
    )

    assert recommendation.notional == pytest.approx(2500.0)
    assert recommendation.notional * recommendation.stop_pct == pytest.approx(100.0)


def test_no_candidates_below_thresholds() -> None:
    recommendations = build_recommendations(
        [_aggregate(0.001, 0.60)],
        {("BTCUSD", "1d"): 100.0},
        RiskConfig(),
    )
    assert recommendations == []


def test_missing_close_is_skipped() -> None:
    recommendations = build_recommendations(
        [_aggregate(0.02, 0.60)],
        {},
        RiskConfig(),
    )
    assert recommendations == []


def test_stop_pct_is_clamped() -> None:
    high = build_recommendations(
        [_aggregate(0.02, 0.60, atr_pct=0.5)],
        {("BTCUSD", "1d"): 100.0},
        RiskConfig(),
    )[0]
    low = build_recommendations(
        [_aggregate(0.02, 0.60, atr_pct=0.001)],
        {("BTCUSD", "1d"): 100.0},
        RiskConfig(),
    )[0]
    assert high.stop_pct == 0.15
    assert low.stop_pct == 0.01


def test_invalid_risk_config() -> None:
    with pytest.raises(ValueError, match="capital"):
        RiskConfig(capital=0)
