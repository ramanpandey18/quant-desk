from __future__ import annotations

from datetime import UTC, datetime, timedelta

from quant_desk.config import SymbolConfig, UniverseConfig
from quant_desk.models import Candle
from quant_desk.readiness import check_nightly_readiness
from quant_desk.storage import Storage


def _universe(*timeframes: str) -> UniverseConfig:
    return UniverseConfig(
        name="test",
        timeframes=list(timeframes),
        symbols=[
            SymbolConfig(
                symbol="BTCUSD",
                asset="BTC",
                tier="A",
                role="core",
                max_equity_pct=15,
            )
        ],
    )


def _candle(ts: datetime, resolution: str) -> Candle:
    return Candle(
        symbol="BTCUSD",
        resolution=resolution,
        ts=ts,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1.0,
    )


def test_readiness_accepts_fresh_candles(tmp_path) -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_candles([_candle(ts, "1d")])
        result = check_nightly_readiness(
            storage,
            _universe("1d"),
            as_of=ts + timedelta(hours=40),
            run_quality=False,
        )
    assert result.ready
    assert result.errors == ()


def test_readiness_blocks_missing_candles(tmp_path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        result = check_nightly_readiness(
            storage,
            _universe("4h"),
            as_of=datetime(2026, 1, 1, tzinfo=UTC),
            run_quality=False,
        )
    assert not result.ready
    assert "missing candles for BTCUSD 4h" in result.errors


def test_readiness_blocks_stale_candles(tmp_path) -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_candles([_candle(ts, "4h")])
        result = check_nightly_readiness(
            storage,
            _universe("4h"),
            as_of=ts + timedelta(hours=13),
            run_quality=False,
        )
    assert not result.ready
    assert any("stale candles" in error for error in result.errors)


def test_readiness_blocks_future_candles(tmp_path) -> None:
    ts = datetime(2026, 1, 2, tzinfo=UTC)
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_candles([_candle(ts, "1d")])
        result = check_nightly_readiness(
            storage,
            _universe("1d"),
            as_of=datetime(2026, 1, 1, tzinfo=UTC),
            run_quality=False,
        )
    assert not result.ready
    assert any("future candle" in error for error in result.errors)
