from __future__ import annotations

from datetime import UTC, datetime, timedelta

from quant_desk.models import Candle, FundingRate, OpenInterest
from quant_desk.quality import check_candles, check_funding_rates, check_open_interest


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


def _funding(index: int, *, rate: float = 0.01) -> FundingRate:
    return FundingRate(
        symbol="BTCUSD",
        resolution="1d",
        ts=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index),
        funding_rate=rate,
    )


def _open_interest(index: int, *, close: float = 100.0) -> OpenInterest:
    return OpenInterest(
        symbol="BTCUSD",
        resolution="1d",
        ts=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index),
        open=close - 1,
        high=close + 2,
        low=close - 2,
        close=close,
    )


def test_clean_derivatives_have_no_issues() -> None:
    assert check_funding_rates([_funding(0), _funding(1, rate=-0.02)]) == []
    assert check_open_interest([_open_interest(0), _open_interest(1)]) == []


def test_detects_derivative_gaps_and_duplicates() -> None:
    funding_gap = check_funding_rates([_funding(0), _funding(3)])
    assert any(issue.issue_type == "missing_bars" for issue in funding_gap)

    duplicate = _open_interest(0)
    oi_duplicate = check_open_interest([duplicate, duplicate])
    assert any(issue.issue_type == "duplicate_timestamp" for issue in oi_duplicate)


def test_detects_invalid_derivative_values() -> None:
    bad_funding = check_funding_rates([_funding(0, rate=float("nan"))])
    assert any(issue.issue_type == "invalid_funding_rate" for issue in bad_funding)

    bad_oi = check_open_interest(
        [
            OpenInterest(
                symbol="BTCUSD",
                resolution="1d",
                ts=datetime(2026, 1, 1, tzinfo=UTC),
                open=-1.0,
                high=1.0,
                low=-1.0,
                close=1.0,
            )
        ]
    )
    assert any(issue.issue_type == "invalid_open_interest" for issue in bad_oi)


def test_empty_derivative_datasets() -> None:
    funding = check_funding_rates([], symbol="BTCUSD", resolution="4h")
    open_interest = check_open_interest([], symbol="BTCUSD", resolution="4h")
    assert funding[0].issue_type == "empty_dataset"
    assert open_interest[0].issue_type == "empty_dataset"
