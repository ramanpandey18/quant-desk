from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from quant_desk.models import Candle, Instrument
from quant_desk.storage import Storage


def _candle(index: int, close: float = 100.0) -> Candle:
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


def test_upsert_and_coverage(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        assert storage.upsert_candles([_candle(0), _candle(1)]) == 2
        coverage = storage.coverage()
        assert len(coverage) == 1
        assert coverage[0]["symbol"] == "BTCUSD"
        assert coverage[0]["resolution"] == "1d"
        assert coverage[0]["rows"] == 2


def test_upsert_replaces_existing_candle(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_candles([_candle(0, close=100.0)])
        storage.upsert_candles([_candle(0, close=120.0)])
        candles = storage.read_candles("BTCUSD", "1d")
        assert len(candles) == 1
        assert candles[0].close == 120.0
        assert candles[0].ts.tzinfo is not None
        assert candles[0].ts.utcoffset() == timedelta(0)


def test_instruments_and_parquet_export(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_instruments(
            [
                Instrument(
                    symbol="BTCUSD",
                    product_id=27,
                    description="Bitcoin Perpetual",
                    contract_type="perpetual_futures",
                    underlying_asset="BTC",
                    quoting_asset="USD",
                    contract_value=0.001,
                    tick_size=0.5,
                    taker_fee=0.0005,
                    maker_fee=0.0002,
                    funding_interval_seconds=28800,
                    max_leverage_notional=100000.0,
                    launch_time=None,
                    state="live",
                    trading_status="operational",
                    raw="{}",
                )
            ]
        )
        storage.upsert_candles([_candle(0), _candle(1)])
        paths = storage.export_parquet(tmp_path / "parquet")
        assert len(paths) == 4
        assert all(path.exists() for path in paths)
