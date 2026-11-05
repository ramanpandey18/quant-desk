from __future__ import annotations

from datetime import UTC, datetime

from quant_desk.config import Settings, SymbolConfig, UniverseConfig
from quant_desk.ingestion.coinbase import CoinbaseIngestor
from quant_desk.models import IngestResult
from quant_desk.storage import Storage


class FakeCoinbaseClient:
    def __init__(self, candles: list[list[object]]) -> None:
        self.candles = candles

    def get_candles(
        self,
        product_id: str,
        granularity_seconds: int,
        start: int,
        end: int,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for bucket in self.candles:
            if start <= int(bucket[0]) <= end:
                rows.append(
                    {
                        "time": int(bucket[0]),
                        "open": float(bucket[3]),
                        "high": float(bucket[2]),
                        "low": float(bucket[1]),
                        "close": float(bucket[4]),
                        "volume": float(bucket[5]) if len(bucket) > 5 else 0.0,
                    }
                )
        return rows


def _universe(*symbols: str) -> UniverseConfig:
    return UniverseConfig(
        name="test-coinbase",
        timeframes=["1h"],
        symbols=[
            SymbolConfig(
                symbol=symbol,
                asset=symbol,
                tier="A",
                role="core",
                max_equity_pct=15,
                venue="coinbase",
            )
            for symbol in symbols
        ],
    )


def test_coinbase_ingest_candles_stores_coinbase_venue(tmp_path) -> None:
    storage = Storage(tmp_path / "test.duckdb")
    client = FakeCoinbaseClient(candles=[[1767225600, 80.0, 110.0, 90.0, 100.0, 12.0]])
    ingestor = CoinbaseIngestor(client, storage, _universe("BTC-US"), Settings(data_dir=tmp_path))

    result = ingestor.ingest_candles(
        symbol="BTC-US",
        resolution="1h",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 2, 1, tzinfo=UTC),
    )

    assert isinstance(result, IngestResult)
    assert result.status == "success"
    candles = storage.read_candles("BTC-US", "1h", venue="coinbase")
    assert len(candles) == 1
    assert candles[0].venue == "coinbase"
    assert candles[0].source == "coinbase_exchange"
    assert candles[0].close == 100.0


def test_coinbase_ingest_candles_unsupported_resolution(tmp_path) -> None:
    storage = Storage(tmp_path / "test.duckdb")
    client = FakeCoinbaseClient(candles=[[1767225600, 80.0, 110.0, 90.0, 100.0, 12.0]])
    ingestor = CoinbaseIngestor(client, storage, _universe("BTC-US"), Settings(data_dir=tmp_path))

    result = ingestor.ingest_candles(
        symbol="BTC-US",
        resolution="4h",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 2, 1, tzinfo=UTC),
    )

    assert result.status == "failed"
