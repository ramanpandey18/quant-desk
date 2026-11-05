from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

from quant_desk.config import Settings, UniverseConfig
from quant_desk.constants import RESOLUTION_SECONDS
from quant_desk.http import BinanceClient
from quant_desk.ingestion.delta import (
    _fetch_paginated,
    normalize_candles,
    normalize_funding_rates,
    normalize_open_interest,
)
from quant_desk.models import IngestResult
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)

BINANCE_VENUE = "binance"
BINANCE_SOURCE = "binance_fapi"


class BinanceIngestor:
    def __init__(
        self,
        client: BinanceClient,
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
            candles = _fetch_paginated(
                self.client,
                symbol=symbol,
                resolution=resolution,
                start=start,
                end=end,
                page_limit=self.settings.delta_page_limit,
                max_pages=1000,
                normalize=normalize_candles,
                get_ts=lambda candle: candle.ts,
            )
            stored = [replace(candle, venue=BINANCE_VENUE, source=BINANCE_SOURCE) for candle in candles]
            written = self.storage.upsert_candles(stored)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("%s %s: %d candles", symbol, resolution, written)
            return IngestResult("candles", symbol, resolution, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("candle ingestion failed for %s %s", symbol, resolution)
            return IngestResult("candles", symbol, resolution, 0, "failed", str(exc))

    def ingest_funding(self, *, symbol: str, resolution: str, start: datetime, end: datetime) -> IngestResult:
        run_id = self.storage.start_ingest_run(
            dataset="funding",
            symbol=symbol,
            resolution=resolution,
            start_ts=start,
            end_ts=end,
        )
        try:
            rows = self.client.get_funding_rates(symbol, limit=self.settings.delta_page_limit)
            rates = normalize_funding_rates(symbol, resolution, rows)
            stored = [replace(rate, venue=BINANCE_VENUE, source=BINANCE_SOURCE) for rate in rates]
            written = self.storage.upsert_funding_rates(stored)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("%s %s: %d funding rates", symbol, resolution, written)
            return IngestResult("funding", symbol, resolution, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("funding ingestion failed for %s %s", symbol, resolution)
            return IngestResult("funding", symbol, resolution, 0, "failed", str(exc))

    def ingest_open_interest(self, *, symbol: str, resolution: str, start: datetime, end: datetime) -> IngestResult:
        run_id = self.storage.start_ingest_run(
            dataset="open_interest",
            symbol=symbol,
            resolution=resolution,
            start_ts=start,
            end_ts=end,
        )
        try:
            point = self.client.get_open_interest(symbol)
            interest = float(point["openInterest"])
            stored = normalize_open_interest(
                symbol,
                resolution,
                {
                    "time": int(point["time"]),
                    "open": interest,
                    "high": interest,
                    "low": interest,
                    "close": interest,
                },
            )
            stored = replace(stored, venue=BINANCE_VENUE, source=BINANCE_SOURCE)
            written = self.storage.upsert_open_interest([stored])
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("%s %s: %d open interest points", symbol, resolution, written)
            return IngestResult("open_interest", symbol, resolution, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("open interest ingestion failed for %s %s", symbol, resolution)
            return IngestResult("open_interest", symbol, resolution, 0, "failed", str(exc))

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
        selected_symbols = self.resolve_symbols(symbols)
        selected_resolutions = list(resolutions or self.universe.timeframes)
        selected_categories = list(categories or ("funding", "open-interest"))

        unknown_resolutions = sorted(set(selected_resolutions) - set(RESOLUTION_SECONDS))
        if unknown_resolutions:
            raise ValueError(f"unsupported resolutions: {unknown_resolutions}")
        unknown_categories = sorted(set(selected_categories) - {"funding", "open-interest"})
        if unknown_categories:
            raise ValueError(f"unsupported derivative categories: {unknown_categories}")

        results: list[IngestResult] = []
        for symbol in selected_symbols:
            for resolution in selected_resolutions:
                for category in selected_categories:
                    if category == "funding":
                        results.append(
                            self.ingest_funding(
                                symbol=symbol,
                                resolution=resolution,
                                start=start,
                                end=end,
                            )
                        )
                    else:
                        results.append(
                            self.ingest_open_interest(
                                symbol=symbol,
                                resolution=resolution,
                                start=start,
                                end=end,
                            )
                        )
        return results

    def resolve_symbols(self, symbols: Sequence[str] | None) -> list[str]:
        if symbols:
            wanted = list(dict.fromkeys(symbols))
            known = set(self.universe.symbol_names)
            unknown = sorted(set(wanted) - known)
            if unknown:
                raise ValueError(f"symbols not in universe: {unknown}")
            return wanted
        return self.universe.symbol_names
