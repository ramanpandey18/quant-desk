from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

from quant_desk.models import Candle, FundingRate, Instrument, OpenInterest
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
        assert coverage[0]["venue"] == "delta_india"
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


def test_venue_filter_keeps_sources_separate(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        delta_candle = _candle(0)
        yahoo_candle = Candle(
            symbol="BTCUSD",
            resolution="1d",
            ts=delta_candle.ts,
            open=100.0,
            high=102.0,
            low=99.0,
            close=101.0,
            volume=5.0,
            venue="yahoo",
            source="yahoo_chart",
        )
        storage.upsert_candles([delta_candle, yahoo_candle])
        assert len(storage.read_candles("BTCUSD", "1d", venue="delta_india")) == 1
        assert len(storage.read_candles("BTCUSD", "1d", venue="yahoo")) == 1
        assert len(storage.coverage()) == 2


def test_funding_and_open_interest_roundtrip(tmp_path: Path) -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    with Storage(tmp_path / "test.duckdb") as storage:
        assert storage.upsert_funding_rates(
            [
                FundingRate(
                    symbol="BTCUSD",
                    resolution="4h",
                    ts=ts,
                    funding_rate=-0.0045,
                )
            ]
        ) == 1
        assert storage.upsert_open_interest(
            [
                OpenInterest(
                    symbol="BTCUSD",
                    resolution="4h",
                    ts=ts,
                    open=800.0,
                    high=900.0,
                    low=750.0,
                    close=875.0,
                )
            ]
        ) == 1

        rates = storage.read_funding_rates("BTCUSD", "4h")
        points = storage.read_open_interest("BTCUSD", "4h")
        assert rates[0].funding_rate == -0.0045
        assert rates[0].ts.tzinfo is not None
        assert points[0].close == 875.0
        assert points[0].ts.tzinfo is not None
        assert storage.funding_coverage()[0]["rows"] == 1
        assert storage.open_interest_coverage()[0]["rows"] == 1


def test_latest_closes(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_candles([_candle(0, close=100.0), _candle(1, close=120.0)])
        closes = storage.latest_closes(["BTCUSD"], ["1d"])
        assert closes[("BTCUSD", "1d")] == 120.0
        times = storage.latest_candle_times(["BTCUSD"], ["1d"])
        assert times[("BTCUSD", "1d")] == datetime(2026, 1, 2, tzinfo=UTC)


def test_watchlist_roundtrip_preserves_added_at(tmp_path: Path) -> None:
    added = datetime(2026, 1, 1, tzinfo=UTC)
    with Storage(tmp_path / "test.duckdb") as storage:
        entry = storage.add_watchlist_symbol("PEPEUSD", "PEPE", added_at=added)
        assert entry.symbol == "PEPEUSD"
        assert entry.status == "research"
        assert entry.added_at == added

        updated = storage.add_watchlist_symbol(
            "pepeusd",
            "pepe",
            notes="research only",
            added_at=datetime(2026, 2, 1, tzinfo=UTC),
        )
        assert updated.added_at == added
        assert updated.notes == "research only"

        entries = storage.read_watchlist("PEPEUSD")
        assert len(entries) == 1
        assert entries[0].notes == "research only"


def test_watchlist_rejects_unknown_status(tmp_path: Path) -> None:
    with (
        Storage(tmp_path / "test.duckdb") as storage,
        pytest.raises(ValueError, match="unsupported watchlist status"),
    ):
        storage.add_watchlist_symbol("PEPEUSD", "PEPE", status="live")


def test_read_only_storage_opens_existing_database(tmp_path: Path) -> None:
    path = tmp_path / "test.duckdb"
    with Storage(path):
        pass

    with Storage(path, read_only=True) as storage:
        assert storage.coverage() == []
        assert storage.read_candles("BTCUSD", "1d") == []


def test_read_watchlist_handles_old_database(tmp_path: Path) -> None:
    path = tmp_path / "old.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE legacy (id INTEGER)")
    con.close()

    with Storage(path, read_only=True) as storage:
        assert storage.read_watchlist() == []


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
        assert len(paths) == 14
        assert all(path.exists() for path in paths)


def test_nightly_run_ledger(tmp_path: Path) -> None:
    start = datetime(2026, 1, 1, 15, 30, tzinfo=UTC)
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.start_nightly_run(
            "run-1",
            started_at=start,
            refresh_start=start - timedelta(days=30),
            refresh_end=start,
        )
        storage.finish_nightly_run(
            "run-1",
            finished_at=start + timedelta(minutes=2),
            status="degraded",
            signals=4,
            recommendations=1,
            saved=1,
            paper_evaluated=2,
            paper_skipped=0,
            warnings=["context failed"],
        )
        runs = storage.read_nightly_runs()
    assert len(runs) == 1
    assert runs[0].run_id == "run-1"
    assert runs[0].status == "degraded"
    assert runs[0].signals == 4
    assert runs[0].recommendations == 1
    assert runs[0].saved == 1
    assert runs[0].warnings == ("context failed",)
