from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from quant_desk.ingestion.delta import (
    fetch_candles_paginated,
    fetch_funding_history_paginated,
    normalize_candle,
    normalize_funding_rate,
    normalize_instrument,
    normalize_open_interest,
    normalize_ticker,
)


def _row(ts: datetime, close: float = 100.0) -> dict[str, object]:
    return {
        "time": int(ts.timestamp()),
        "open": close - 1,
        "high": close + 2,
        "low": close - 2,
        "close": close,
        "volume": 10.0,
    }


class FakeCandleClient:
    def __init__(self, rows: list[dict[str, object]], page_limit: int) -> None:
        self.rows = sorted(rows, key=lambda row: int(row["time"]), reverse=True)
        self.page_limit = page_limit
        self.calls: list[tuple[int, int]] = []

    def get_candles(
        self,
        symbol: str,
        resolution: str,
        start: int,
        end: int,
    ) -> list[dict[str, object]]:
        self.calls.append((start, end))
        selected = [row for row in self.rows if start <= int(row["time"]) <= end]
        return selected[: self.page_limit]


def test_normalize_candle() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    candle = normalize_candle("BTCUSD", "1d", _row(ts))
    assert candle.symbol == "BTCUSD"
    assert candle.resolution == "1d"
    assert candle.ts == ts
    assert candle.close == 100.0


def test_normalize_candle_rejects_bad_ohlc() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    row = _row(ts)
    row["high"] = 50.0
    with pytest.raises(ValueError, match="high is below"):
        normalize_candle("BTCUSD", "1d", row)


def test_fetch_candles_paginates_backwards() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [_row(start + timedelta(days=index), close=100 + index) for index in range(10)]
    end = start + timedelta(days=10)
    client = FakeCandleClient(rows, page_limit=3)

    candles = fetch_candles_paginated(
        client,  # type: ignore[arg-type]
        symbol="BTCUSD",
        resolution="1d",
        start=start,
        end=end,
        page_limit=3,
    )

    assert len(candles) == 10
    assert candles[0].ts == start
    assert candles[-1].ts == start + timedelta(days=9)
    assert len(client.calls) >= 4
    assert all(call[0] == int(start.timestamp()) for call in client.calls)


def test_normalize_funding_rate_allows_negative() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    rate = normalize_funding_rate(
        "BTCUSD",
        "4h",
        {
            "time": int(ts.timestamp()),
            "open": -0.0045,
            "high": -0.0045,
            "low": -0.0045,
            "close": -0.0045,
            "volume": None,
        },
    )
    assert rate.funding_rate == -0.0045
    assert rate.ts == ts


def test_normalize_open_interest() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    point = normalize_open_interest(
        "BTCUSD",
        "4h",
        {
            "time": int(ts.timestamp()),
            "open": 800.0,
            "high": 900.0,
            "low": 750.0,
            "close": 875.0,
            "volume": None,
        },
    )
    assert point.close == 875.0
    assert point.high == 900.0


def test_normalize_open_interest_rejects_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        normalize_open_interest(
            "BTCUSD",
            "4h",
            {
                "time": 0,
                "open": -1.0,
                "high": 1.0,
                "low": -1.0,
                "close": 1.0,
                "volume": None,
            },
        )


def test_fetch_funding_history_paginates_backwards() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        {
            "time": int((start + timedelta(hours=4 * index)).timestamp()),
            "open": 0.01,
            "high": 0.01,
            "low": 0.01,
            "close": 0.01,
            "volume": None,
        }
        for index in range(10)
    ]
    client = FakeCandleClient(rows, page_limit=3)

    rates = fetch_funding_history_paginated(
        client,  # type: ignore[arg-type]
        symbol="BTCUSD",
        resolution="4h",
        start=start,
        end=start + timedelta(hours=40),
        page_limit=3,
    )

    assert len(rates) == 10
    assert rates[0].ts == start
    assert rates[0].symbol == "BTCUSD"
    assert len(client.calls) >= 4


def test_normalize_instrument() -> None:
    instrument = normalize_instrument(
        {
            "id": 27,
            "symbol": "BTCUSD",
            "description": "Bitcoin Perpetual",
            "contract_type": "perpetual_futures",
            "underlying_asset": {"symbol": "BTC"},
            "quoting_asset": {"symbol": "USD"},
            "contract_value": "0.001",
            "tick_size": "0.5",
            "taker_commission_rate": "0.0005",
            "maker_commission_rate": "0.0002",
            "product_specs": {"rate_exchange_interval": 28800},
            "max_leverage_notional": "100000",
            "launch_time": "2023-12-18T13:10:39Z",
            "state": "live",
            "trading_status": "operational",
        }
    )
    assert instrument.product_id == 27
    assert instrument.underlying_asset == "BTC"
    assert instrument.funding_interval_seconds == 28800
    assert instrument.launch_time is not None


def test_normalize_ticker() -> None:
    snapshot = normalize_ticker(
        "BTCUSD",
        {
            "time": "2026-10-28T16:57:46.95498132Z",
            "mark_price": "81203.8",
            "spot_price": "81239.4",
            "funding_rate": "0.01",
            "oi_contracts": "772787",
            "oi_value_usd": "62780752.2",
            "turnover_usd": "1145340625.5",
            "quotes": {"best_bid": "81204", "best_ask": "81204.5"},
        },
    )
    assert snapshot.symbol == "BTCUSD"
    assert snapshot.funding_rate == 0.01
    assert snapshot.oi_contracts == 772787
    assert snapshot.best_bid == 81204.0
    assert snapshot.observed_at.tzinfo is not None
