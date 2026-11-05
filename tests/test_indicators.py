from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from quant_desk.indicators import moving_average_snapshot
from quant_desk.models import Candle

START = datetime(2026, 1, 1, tzinfo=UTC)


def _candles(values: list[float]) -> list[Candle]:
    return [
        Candle(
            symbol="BTCUSD",
            resolution="1d",
            ts=START + timedelta(days=index),
            open=value,
            high=value,
            low=value,
            close=value,
            volume=1.0,
        )
        for index, value in enumerate(values)
    ]


def test_moving_average_snapshot_computes_known_values() -> None:
    snapshot = moving_average_snapshot(
        _candles([float(value) for value in range(1, 251)]),
        symbol="BTCUSD",
        as_of=START + timedelta(days=250),
    )

    assert snapshot is not None
    assert snapshot.price == 250.0
    assert snapshot.sma_50 == pytest.approx(225.5)
    assert snapshot.sma_200 == pytest.approx(150.5)
    assert snapshot.price_vs_sma_50 == pytest.approx(250.0 / 225.5 - 1.0)
    assert snapshot.price_vs_sma_200 == pytest.approx(250.0 / 150.5 - 1.0)
    assert snapshot.sma_trend_50_200 == pytest.approx(225.5 / 150.5 - 1.0)
    assert snapshot.cross == "golden"
    assert snapshot.bar_ts == START + timedelta(days=249)


def test_moving_average_snapshot_ignores_unclosed_bars() -> None:
    snapshot = moving_average_snapshot(
        _candles([float(value) for value in range(1, 252)]),
        symbol="BTCUSD",
        as_of=START + timedelta(days=250),
    )

    assert snapshot is not None
    assert snapshot.price == 250.0
    assert snapshot.bar_ts == START + timedelta(days=249)


def test_moving_average_snapshot_handles_short_history() -> None:
    snapshot = moving_average_snapshot(
        _candles([float(value) for value in range(1, 101)]),
        symbol="BTCUSD",
        as_of=START + timedelta(days=100),
    )

    assert snapshot is not None
    assert snapshot.sma_50 == pytest.approx(75.5)
    assert snapshot.sma_200 is None
    assert snapshot.price_vs_sma_200 is None
    assert snapshot.sma_trend_50_200 is None
    assert snapshot.cross is None


def test_moving_average_snapshot_detects_death_cross() -> None:
    snapshot = moving_average_snapshot(
        _candles([float(value) for value in range(250, 0, -1)]),
        symbol="BTCUSD",
        as_of=START + timedelta(days=250),
    )

    assert snapshot is not None
    assert snapshot.price == 1.0
    assert snapshot.sma_50 == pytest.approx(25.5)
    assert snapshot.sma_200 == pytest.approx(100.5)
    assert snapshot.cross == "death"


def test_moving_average_snapshot_returns_none_without_closed_bars() -> None:
    snapshot = moving_average_snapshot(
        _candles([100.0]),
        symbol="BTCUSD",
        as_of=START,
    )

    assert snapshot is None
