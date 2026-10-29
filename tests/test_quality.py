from __future__ import annotations

from datetime import UTC, datetime, timedelta

from quant_desk.models import Candle
from quant_desk.quality import check_candles


def _candle(index: int, *, close: float = 100.0) -> Candle:
    return Candle(
        symbol="BTCUSD",
        resolution="1d",
        ts=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index),
        open=close - 1,
        high=close + 2,
        low=close - 2,
        close=close,
        volume=10.0,
    )


def test_clean_candles_have_no_issues() -> None:
    assert check_candles([_candle(0), _candle(1), _candle(2)]) == []


def test_detects_missing_bars() -> None:
    issues = check_candles([_candle(0), _candle(3)])
    assert any(issue.issue_type == "missing_bars" for issue in issues)


def test_detects_duplicate_timestamp() -> None:
    duplicate = _candle(0)
    issues = check_candles([duplicate, duplicate])
    assert any(issue.issue_type == "duplicate_timestamp" for issue in issues)


def test_detects_invalid_high_and_volume() -> None:
    candle = _candle(0)
    broken = Candle(
        symbol=candle.symbol,
        resolution=candle.resolution,
        ts=candle.ts,
        open=candle.open,
        high=candle.low - 1,
        low=candle.low,
        close=candle.close,
        volume=-1,
    )
    issues = check_candles([broken])
    types = {issue.issue_type for issue in issues}
    assert "invalid_high" in types
    assert "invalid_volume" in types


def test_empty_dataset() -> None:
    issues = check_candles([])
    assert issues[0].issue_type == "empty_dataset"
