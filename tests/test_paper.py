from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from quant_desk.models import Candle
from quant_desk.paper import (
    build_paper_report,
    evaluate_paper_recommendation,
    summarize_paper,
)
from quant_desk.portfolio import Recommendation
from quant_desk.storage import Storage

DECISION = datetime(2026, 1, 1, 15, 30, tzinfo=UTC)


def _candle(
    ts: datetime,
    *,
    high: float,
    low: float,
    close: float,
) -> Candle:
    return Candle(
        symbol="BTCUSD",
        resolution="1d",
        ts=ts,
        open=close,
        high=high,
        low=low,
        close=close,
        volume=1.0,
    )


def _recommendation(side: str = "long") -> Recommendation:
    if side == "long":
        stop, target = 96.0, 108.0
    else:
        stop, target = 104.0, 92.0
    return Recommendation(
        symbol="BTCUSD",
        side=side,
        resolution="1d",
        decision_ts=DECISION,
        entry=100.0,
        stop=stop,
        target=target,
        stop_pct=0.04,
        target_pct=0.08,
        notional=5000.0,
        weight=0.05,
        expected_return=0.02,
        probability_up=0.6,
    )


def _paper(side: str = "long"):
    with Storage(":memory:") as storage:
        storage.save_paper_recommendations([_recommendation(side)], horizon_days=7)
        return storage.read_paper_recommendations()[0]


def test_paper_long_stop() -> None:
    candles = [
        _candle(DECISION + timedelta(days=1), high=101, low=95, close=97),
        _candle(DECISION + timedelta(days=7), high=105, low=98, close=102),
    ]
    outcome = evaluate_paper_recommendation(_paper(), candles)
    assert outcome is not None
    assert outcome.exit_reason == "stop"
    assert outcome.exit_price == 96.0
    assert outcome.r_multiple == pytest.approx(-1.04)


def test_paper_long_target() -> None:
    candles = [
        _candle(DECISION + timedelta(days=1), high=109, low=99, close=107),
        _candle(DECISION + timedelta(days=7), high=110, low=100, close=105),
    ]
    outcome = evaluate_paper_recommendation(_paper(), candles)
    assert outcome is not None
    assert outcome.exit_reason == "target"
    assert outcome.exit_price == 108.0
    assert outcome.r_multiple == pytest.approx(1.96)


def test_paper_short_stop() -> None:
    candles = [_candle(DECISION + timedelta(days=1), high=105, low=99, close=103)]
    outcome = evaluate_paper_recommendation(_paper("short"), candles)
    assert outcome is not None
    assert outcome.exit_reason == "stop"
    assert outcome.exit_price == 104.0
    assert outcome.realized_return == pytest.approx(-0.0416)


def test_paper_short_target() -> None:
    candles = [_candle(DECISION + timedelta(days=1), high=101, low=91, close=93)]
    outcome = evaluate_paper_recommendation(_paper("short"), candles)
    assert outcome is not None
    assert outcome.exit_reason == "target"
    assert outcome.exit_price == 92.0
    assert outcome.realized_return == pytest.approx(0.0784)


def test_paper_horizon_exit() -> None:
    candles = [
        _candle(DECISION + timedelta(days=1), high=102, low=99, close=101),
        _candle(DECISION + timedelta(days=7), high=103, low=100, close=102),
    ]
    outcome = evaluate_paper_recommendation(_paper(), candles)
    assert outcome is not None
    assert outcome.exit_reason == "horizon"
    assert outcome.exit_price == 102.0
    assert outcome.realized_return == pytest.approx(0.0184)


def test_paper_waits_for_horizon() -> None:
    candles = [_candle(DECISION + timedelta(days=3), high=102, low=99, close=101)]
    assert evaluate_paper_recommendation(_paper(), candles) is None


def test_paper_stop_wins_same_bar() -> None:
    candles = [_candle(DECISION + timedelta(days=1), high=109, low=95, close=100)]
    outcome = evaluate_paper_recommendation(_paper(), candles)
    assert outcome is not None
    assert outcome.exit_reason == "stop"


def test_paper_summary() -> None:
    with Storage(":memory:") as storage:
        storage.save_paper_recommendations([_recommendation()], horizon_days=7)
        item = storage.read_paper_recommendations()[0]
        storage.update_paper_outcome(
            item,
            exit_ts=DECISION + timedelta(days=1),
            exit_price=108.0,
            exit_reason="target",
            gross_return=0.08,
            realized_return=0.08,
            r_multiple=2.0,
        )
        recommendations = storage.read_paper_recommendations()
    stats = summarize_paper(recommendations)
    assert stats.closed == 1
    assert stats.wins == 1
    assert stats.targets == 1
    assert stats.total_r == pytest.approx(2.0)


def test_paper_rerun_updates_open_recommendation() -> None:
    with Storage(":memory:") as storage:
        storage.save_paper_recommendations([_recommendation()], horizon_days=7)
        changed = replace(_recommendation(), expected_return=0.03)
        storage.save_paper_recommendations([changed], horizon_days=7)
        item = storage.read_paper_recommendations()[0]
    assert item.expected_return == pytest.approx(0.03)
    assert item.exit_ts is None


def test_paper_rerun_preserves_evaluated_outcome() -> None:
    with Storage(":memory:") as storage:
        storage.save_paper_recommendations([_recommendation()], horizon_days=7)
        item = storage.read_paper_recommendations()[0]
        storage.update_paper_outcome(
            item,
            exit_ts=DECISION + timedelta(days=1),
            exit_price=108.0,
            exit_reason="target",
            gross_return=0.08,
            realized_return=0.08,
            r_multiple=2.0,
        )
        changed = replace(_recommendation(), expected_return=0.03, entry=101.0)
        storage.save_paper_recommendations([changed], horizon_days=7)
        item = storage.read_paper_recommendations()[0]
    assert item.expected_return == pytest.approx(0.02)
    assert item.entry == pytest.approx(100.0)
    assert item.exit_reason == "target"
    assert item.realized_return == pytest.approx(0.08)
    assert item.r_multiple == pytest.approx(2.0)


def test_paper_zero_costs_match_gross_return() -> None:
    with Storage(":memory:") as storage:
        storage.save_paper_recommendations(
            [_recommendation()],
            horizon_days=7,
            fee_bps=0.0,
            slippage_bps=0.0,
        )
        item = storage.read_paper_recommendations()[0]
    candles = [_candle(DECISION + timedelta(days=1), high=109, low=99, close=107)]
    outcome = evaluate_paper_recommendation(item, candles)
    assert outcome is not None
    assert outcome.gross_return == pytest.approx(0.08)
    assert outcome.realized_return == pytest.approx(0.08)
    assert outcome.r_multiple == pytest.approx(2.0)


def test_paper_default_costs_are_stored() -> None:
    item = _paper()
    assert item.fee_bps == pytest.approx(5.0)
    assert item.slippage_bps == pytest.approx(3.0)


def test_paper_report_includes_calibration_and_groups() -> None:
    long = _paper()
    short = _paper("short")
    long_closed = replace(
        long,
        exit_ts=DECISION + timedelta(days=1),
        exit_price=108.0,
        exit_reason="target",
        gross_return=0.08,
        realized_return=0.07,
        r_multiple=1.75,
    )
    short_closed = replace(
        short,
        probability_up=0.4,
        exit_ts=DECISION + timedelta(days=1),
        exit_price=92.0,
        exit_reason="target",
        gross_return=0.08,
        realized_return=0.07,
        r_multiple=1.75,
    )
    report = build_paper_report([long_closed, short_closed])
    assert report.stats.closed == 2
    assert report.stats.wins == 2
    assert report.expectancy_r == pytest.approx(1.75)
    assert report.max_drawdown_r == pytest.approx(0.0)
    assert report.brier_score == pytest.approx(0.16)
    assert report.by_symbol[0].key == "BTCUSD"
    assert report.by_symbol[0].trades == 2
    assert [bucket.lower for bucket in report.calibration] == [0.4, 0.6]
    assert report.calibration[0].actual_up == pytest.approx(0.0)
    assert report.calibration[1].actual_up == pytest.approx(1.0)


def test_paper_take_and_skip_status() -> None:
    with Storage(":memory:") as storage:
        storage.save_paper_recommendations([_recommendation()], horizon_days=7)
        item = storage.read_paper_recommendations()[0]
        assert item.decision_status == "proposed"
        storage.set_paper_decision(
            item.decision_ts,
            item.symbol,
            item.resolution,
            taken=True,
            notes="manual paper entry",
        )
        taken = storage.read_paper_recommendations()[0]
        assert taken.decision_status == "taken"
        assert taken.taken is True
        assert taken.notes == "manual paper entry"
        storage.set_paper_decision(
            item.decision_ts,
            item.symbol,
            item.resolution,
            taken=False,
            skip_reason="not enough conviction",
        )
        skipped = storage.read_paper_recommendations()[0]
        assert skipped.decision_status == "skipped"
        assert skipped.skip_reason == "not enough conviction"
