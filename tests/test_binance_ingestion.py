from __future__ import annotations

from datetime import UTC, datetime

from quant_desk.config import Settings, SymbolConfig, UniverseConfig
from quant_desk.ingestion.binance import BinanceIngestor
from quant_desk.models import IngestResult
from quant_desk.storage import Storage


class FakeBinanceClient:
    def __init__(
        self,
        candles: list[dict[str, object]],
        funding: list[dict[str, object]],
        open_interest: dict[str, object],
    ) -> None:
        self.candles = candles
        self.funding = funding
        self.open_interest = open_interest
        self.candle_calls: list[tuple[str, str, int, int]] = []

    def get_candles(
        self,
        symbol: str,
        resolution: str,
        start: int,
        end: int,
    ) -> list[dict[str, object]]:
        self.candle_calls.append((symbol, resolution, start, end))
        return [row for row in self.candles if start <= int(row["time"]) <= end]

    def get_funding_rates(self, symbol: str, limit: int = 100) -> list[dict[str, object]]:
        return self.funding

    def get_open_interest(self, symbol: str) -> dict[str, object]:
        return self.open_interest


def _candle_row(ts: datetime, close: float = 100.0) -> dict[str, object]:
    return {
        "time": int(ts.timestamp()),
        "open": close - 1.0,
        "high": close + 2.0,
        "low": close - 2.0,
        "close": close,
        "volume": 10.0,
    }


def _universe(*symbols: str) -> UniverseConfig:
    return UniverseConfig(
        name="test-binance",
        timeframes=["1d"],
        symbols=[
            SymbolConfig(
                symbol=symbol,
                asset=symbol,
                tier="A",
                role="core",
                max_equity_pct=15,
                venue="binance",
            )
            for symbol in symbols
        ],
    )


def test_binance_ingest_candles_stores_binance_venue(tmp_path) -> None:
    storage = Storage(tmp_path / "test.duckdb")
    client = FakeBinanceClient(
        candles=[_candle_row(datetime(2026, 1, 1, tzinfo=UTC))],
        funding=[],
        open_interest={},
    )
    ingestor = BinanceIngestor(client, storage, _universe("BTCUSDT"), Settings(data_dir=tmp_path))

    result = ingestor.ingest_candles(
        symbol="BTCUSDT",
        resolution="1d",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 2, 1, tzinfo=UTC),
    )

    assert isinstance(result, IngestResult)
    assert result.status == "success"
    candles = storage.read_candles("BTCUSDT", "1d", venue="binance")
    assert len(candles) == 1
    assert candles[0].venue == "binance"
    assert candles[0].source == "binance_fapi"
    assert candles[0].close == 100.0


def test_binance_ingest_funding_stores_binance_venue(tmp_path) -> None:
    storage = Storage(tmp_path / "test.duckdb")
    client = FakeBinanceClient(
        candles=[],
        funding=[{"time": int(datetime(2026, 1, 1, tzinfo=UTC).timestamp()), "close": 0.01}],
        open_interest={},
    )
    ingestor = BinanceIngestor(client, storage, _universe("BTCUSDT"), Settings(data_dir=tmp_path))

    result = ingestor.ingest_funding(
        symbol="BTCUSDT",
        resolution="4h",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 2, 1, tzinfo=UTC),
    )

    assert result.status == "success"
    rates = storage.read_funding_rates("BTCUSDT", "4h", venue="binance")
    assert len(rates) == 1
    assert rates[0].funding_rate == 0.01


def test_binance_ingest_open_interest_stores_binance_venue(tmp_path) -> None:
    storage = Storage(tmp_path / "test.duckdb")
    client = FakeBinanceClient(
        candles=[],
        funding=[],
        open_interest={"symbol": "BTCUSDT", "openInterest": 123.0, "time": 1767225600},
    )
    ingestor = BinanceIngestor(client, storage, _universe("BTCUSDT"), Settings(data_dir=tmp_path))

    result = ingestor.ingest_open_interest(
        symbol="BTCUSDT",
        resolution="4h",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 2, 1, tzinfo=UTC),
    )

    assert result.status == "success"
    points = storage.read_open_interest("BTCUSDT", "4h", venue="binance")
    assert len(points) == 1
    assert points[0].close == 123.0


def test_binance_backfill_returns_results(tmp_path) -> None:
    storage = Storage(tmp_path / "test.duckdb")
    client = FakeBinanceClient(
        candles=[_candle_row(datetime(2026, 1, 1, tzinfo=UTC))],
        funding=[],
        open_interest={},
    )
    ingestor = BinanceIngestor(client, storage, _universe("BTCUSDT"), Settings(data_dir=tmp_path))

    results = ingestor.backfill(
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 2, 1, tzinfo=UTC),
        symbols=["BTCUSDT"],
        resolutions=["1d"],
    )

    assert len(results) == 1
    assert results[0].status == "success"


def test_binance_resolve_symbols_rejects_unknown(tmp_path) -> None:
    storage = Storage(tmp_path / "test.duckdb")
    ingestor = BinanceIngestor(FakeBinanceClient([], [], {}), storage, _universe("BTCUSDT"), Settings(data_dir=tmp_path))

    try:
        ingestor.resolve_symbols(["NOTINUNIVERSE"])
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "NOTINUNIVERSE" in str(exc)
