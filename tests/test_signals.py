from __future__ import annotations

import math
from datetime import UTC, datetime, time, timedelta

import pytest

from quant_desk.signals import build_signals


def _dataset(days: int = 400) -> tuple[list[str], list[tuple[object, ...]]]:
    columns = ["symbol", "resolution", "ts", "signal", "label_ret_1d"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        (
            "BTCUSD",
            "1d",
            start + timedelta(days=index),
            math.sin(index / 10),
            0.01 * math.sin(index / 10) + 0.0005 * math.cos(index / 3),
        )
        for index in range(days)
    ]
    return columns, rows


def test_build_signals_uses_latest_decision() -> None:
    columns, rows = _dataset()
    signals = build_signals(
        columns,
        rows,
        horizon_days=1,
        decision_time_utc=time(15, 30),
        min_train_rows=100,
        gbm_iterations=20,
        gbm_leaves=15,
    )

    assert len(signals) == 1
    signal = signals[0]
    assert signal.symbol == "BTCUSD"
    assert signal.resolution == "1d"
    assert signal.decision_ts == datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=400, hours=15, minutes=30)
    assert signal.train_rows >= 100
    assert math.isfinite(signal.expected_return)
    assert 0.0 <= signal.probability_up <= 1.0


def test_build_signals_skips_short_history() -> None:
    columns, rows = _dataset(days=50)
    signals = build_signals(
        columns,
        rows,
        horizon_days=1,
        decision_time_utc=time(15, 30),
        min_train_rows=100,
    )
    assert signals == []


def test_build_signals_requires_positive_min_rows() -> None:
    columns, rows = _dataset()
    with pytest.raises(ValueError, match="min_train_rows"):
        build_signals(columns, rows, horizon_days=1, min_train_rows=0)


def test_build_signals_excludes_unclosed_bars() -> None:
    columns, rows = _dataset()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    as_of = start + timedelta(days=300, hours=12)
    signals = build_signals(
        columns,
        rows,
        horizon_days=1,
        decision_time_utc=time(15, 30),
        min_train_rows=100,
        gbm_iterations=10,
        gbm_leaves=5,
        as_of=as_of,
    )
    assert len(signals) == 1
    assert signals[0].decision_ts == start + timedelta(days=300, hours=12)


def test_build_signals_uses_scheduled_decision_after_close() -> None:
    columns, rows = _dataset()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    as_of = start + timedelta(days=300, hours=16)
    signals = build_signals(
        columns,
        rows,
        horizon_days=1,
        decision_time_utc=time(15, 30),
        min_train_rows=100,
        gbm_iterations=10,
        gbm_leaves=5,
        as_of=as_of,
    )
    assert len(signals) == 1
    assert signals[0].decision_ts == start + timedelta(days=300, hours=15, minutes=30)


def test_build_signals_keeps_latest_1d_signal_when_4h_bar_is_newer() -> None:
    columns = ["symbol", "resolution", "ts", "signal", "label_ret_1d"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows: list[tuple[object, ...]] = []
    for index in range(20):
        timestamp = start + timedelta(days=index)
        rows.append(
            (
                "BTCUSD",
                "1d",
                timestamp,
                math.sin(index / 2),
                0.01 * math.sin(index / 2),
            )
        )
    for index in range(80):
        timestamp = start + timedelta(hours=6 * index)
        rows.append(
            (
                "BTCUSD",
                "4h",
                timestamp,
                math.sin(index / 5),
                0.01 * math.sin(index / 5),
            )
        )
    as_of = start + timedelta(days=19, hours=12)
    signals = build_signals(
        columns,
        rows,
        horizon_days=1,
        decision_time_utc=time(15, 30),
        min_train_rows=10,
        gbm_iterations=10,
        gbm_leaves=5,
        as_of=as_of,
    )

    assert {signal.resolution for signal in signals} == {"1d", "4h"}
    assert {signal.decision_ts for signal in signals} == {as_of}
    assert all(signal.decision_ts <= as_of for signal in signals)


def test_build_signals_returns_empty_before_first_close() -> None:
    columns, rows = _dataset()
    signals = build_signals(
        columns,
        rows,
        horizon_days=1,
        decision_time_utc=time(15, 30),
        min_train_rows=100,
        as_of=datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
    )
    assert signals == []
