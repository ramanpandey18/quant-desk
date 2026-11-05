from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

from quant_desk.config import Settings, UniverseConfig
from quant_desk.constants import RESOLUTION_SECONDS
from quant_desk.http import CoinbaseClient
from quant_desk.ingestion.delta import normalize_candles
from quant_desk.models import IngestResult
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)

COINBASE_VENUE = "coinbase"
COINBASE_SOURCE = "coinbase_exchange"

COINBASE_GRANULARITY_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}


class CoinbaseIngestor:
    def __init__(
        self,
        client: CoinbaseClient,
        storage: Storage,
        universe: UniverseConfig,
        settings: Settings,
    ) -> None:
        self.client = client
        self.storage = storage
        self.universe = universe
        self.settings = settings

    def ingest_candles(self, *, symbol: str, resolution: str, start: datetime, end: datetime) -> IngestResult:
        run_id = self.storage.start_ingest_run(
            dataset="candles",
            symbol=symbol,
            resolution=resolution,
            start_ts=start,
            end_ts=end,
        )
        try:
            granularity_seconds = COINBASE_GRANULARITY_SECONDS.get(resolution)
            if granularity_seconds is None:
                raise ValueError(f"unsupported resolution for Coinbase: {resolution}")

            rows = self.client.get_candles(
                product_id=symbol,
                granularity_seconds=granularity_seconds,
                start=int(start.timestamp()),
                end=int(end.timestamp()),
            )
            candles = normalize_candles(symbol, resolution, rows)
            stored = [replace(candle, venue=COINBASE_VENUE, source=COINBASE_SOURCE) for candle in candles]
            written = self.storage.upsert_candles(stored)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("%s %s: %d candles", symbol, resolution, written)
            return IngestResult("candles", symbol, resolution, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("candle ingestion failed for %s %s", symbol, resolution)
            return IngestResult("candles", symbol, resolution, 0, "failed", str(exc))

    def backfill(
        self,
        *,
        start: datetime,
        end: datetime,
        symbols: Sequence[str] | None = None,
        resolutions: Sequence[str] | None = None,
    ) -> list[IngestResult]:
        selected_symbols = self.resolve_symbols(symbols)
        selected_resolutions = list(resolutions or self.universe.timeframes)
        unknown = sorted(set(selected_resolutions) - set(RESOLUTION_SECONDS))
        if unknown:
            raise ValueError(f"unsupported resolutions: {unknown}")

        results: list[IngestResult] = []
        for symbol in selected_symbols:
            for resolution in selected_resolutions:
                results.append(
                    self.ingest_candles(
                        symbol=symbol,
                        resolution=resolution,
                        start=start,
                        end=end,
                    )
                )
        return results

    def backfill_derivatives(
        self,
        *,
        start: datetime,
        end: datetime,
        symbols: Sequence[str] | None = None,
        resolutions: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
    ) -> list[IngestResult]:
        logger.info("Coinbase derivatives backfill requested but not wired yet")
        return []

    def resolve_symbols(self, symbols: Sequence[str] | None) -> list[str]:
        if symbols:
            wanted = list(dict.fromkeys(symbols))
            known = set(self.universe.symbol_names)
            unknown = sorted(set(wanted) - known)
            if unknown:
                raise ValueError(f"symbols not in universe: {unknown}")
            return wanted
        return self.universe.symbol_names
