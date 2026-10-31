from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from typing import TypeVar

from quant_desk.config import Settings, UniverseConfig
from quant_desk.constants import RESOLUTION_SECONDS
from quant_desk.http import DeltaClient
from quant_desk.models import (
    Candle,
    FundingRate,
    IngestResult,
    Instrument,
    OpenInterest,
    TickerSnapshot,
    float_or_none,
    int_or_none,
    parse_datetime,
    utc_now,
)
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _finite_float(value: object, field: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} is not finite")
    return number


def normalize_candle(symbol: str, resolution: str, row: dict[str, object]) -> Candle:
    if resolution not in RESOLUTION_SECONDS:
        raise ValueError(f"unsupported resolution: {resolution}")

    ts = datetime.fromtimestamp(int(row["time"]), tz=UTC)
    open_ = _finite_float(row["open"], "open")
    high = _finite_float(row["high"], "high")
    low = _finite_float(row["low"], "low")
    close = _finite_float(row["close"], "close")
    volume = _finite_float(row["volume"], "volume")

    if min(open_, high, low, close) <= 0:
        raise ValueError("OHLC prices must be positive")
    if volume < 0:
        raise ValueError("volume must be non-negative")
    if high < max(open_, close, low) - 1e-9:
        raise ValueError("high is below open/close/low")
    if low > min(open_, close, high) + 1e-9:
        raise ValueError("low is above open/close/high")

    return Candle(
        symbol=symbol,
        resolution=resolution,
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
    )


def normalize_candles(
    symbol: str,
    resolution: str,
    rows: Iterable[dict[str, object]],
) -> list[Candle]:
    deduped: dict[datetime, Candle] = {}
    for row in rows:
        try:
            candle = normalize_candle(symbol, resolution, row)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("skipping invalid %s %s candle: %s", symbol, resolution, exc)
            continue
        deduped[candle.ts] = candle
    return sorted(deduped.values(), key=lambda candle: candle.ts)


def normalize_funding_rate(
    symbol: str,
    resolution: str,
    row: dict[str, object],
) -> FundingRate:
    if resolution not in RESOLUTION_SECONDS:
        raise ValueError(f"unsupported resolution: {resolution}")

    return FundingRate(
        symbol=symbol,
        resolution=resolution,
        ts=datetime.fromtimestamp(int(row["time"]), tz=UTC),
        funding_rate=_finite_float(row["close"], "funding_rate"),
    )


def normalize_funding_rates(
    symbol: str,
    resolution: str,
    rows: Iterable[dict[str, object]],
) -> list[FundingRate]:
    deduped: dict[datetime, FundingRate] = {}
    for row in rows:
        try:
            rate = normalize_funding_rate(symbol, resolution, row)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("skipping invalid %s %s funding rate: %s", symbol, resolution, exc)
            continue
        deduped[rate.ts] = rate
    return sorted(deduped.values(), key=lambda rate: rate.ts)


def normalize_open_interest(
    symbol: str,
    resolution: str,
    row: dict[str, object],
) -> OpenInterest:
    if resolution not in RESOLUTION_SECONDS:
        raise ValueError(f"unsupported resolution: {resolution}")

    open_ = _finite_float(row["open"], "open")
    high = _finite_float(row["high"], "high")
    low = _finite_float(row["low"], "low")
    close = _finite_float(row["close"], "close")

    if min(open_, high, low, close) < 0:
        raise ValueError("open interest must be non-negative")
    if high < max(open_, close, low) - 1e-9:
        raise ValueError("high is below open/close/low")
    if low > min(open_, close, high) + 1e-9:
        raise ValueError("low is above open/close/high")

    return OpenInterest(
        symbol=symbol,
        resolution=resolution,
        ts=datetime.fromtimestamp(int(row["time"]), tz=UTC),
        open=open_,
        high=high,
        low=low,
        close=close,
    )


def normalize_open_interest_rows(
    symbol: str,
    resolution: str,
    rows: Iterable[dict[str, object]],
) -> list[OpenInterest]:
    deduped: dict[datetime, OpenInterest] = {}
    for row in rows:
        try:
            point = normalize_open_interest(symbol, resolution, row)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("skipping invalid %s %s open interest: %s", symbol, resolution, exc)
            continue
        deduped[point.ts] = point
    return sorted(deduped.values(), key=lambda point: point.ts)


def normalize_instrument(product: dict[str, object]) -> Instrument:
    underlying = product.get("underlying_asset")
    quoting = product.get("quoting_asset")
    specs = product.get("product_specs")
    specs = specs if isinstance(specs, dict) else {}

    return Instrument(
        symbol=str(product["symbol"]),
        product_id=int_or_none(product.get("id")),
        description=_optional_str(product.get("description")),
        contract_type=_optional_str(product.get("contract_type")),
        underlying_asset=_optional_str(underlying.get("symbol") if isinstance(underlying, dict) else None),
        quoting_asset=_optional_str(quoting.get("symbol") if isinstance(quoting, dict) else None),
        contract_value=float_or_none(product.get("contract_value")),
        tick_size=float_or_none(product.get("tick_size")),
        taker_fee=float_or_none(product.get("taker_commission_rate")),
        maker_fee=float_or_none(product.get("maker_commission_rate")),
        funding_interval_seconds=int_or_none(specs.get("rate_exchange_interval")),
        max_leverage_notional=float_or_none(product.get("max_leverage_notional")),
        launch_time=parse_datetime(_optional_str(product.get("launch_time"))),
        state=_optional_str(product.get("state")),
        trading_status=_optional_str(product.get("trading_status")),
        raw=json.dumps(product, sort_keys=True),
    )


def normalize_ticker(symbol: str, ticker: dict[str, object]) -> TickerSnapshot:
    quotes = ticker.get("quotes")
    quotes = quotes if isinstance(quotes, dict) else {}
    observed_at = parse_datetime(_optional_str(ticker.get("time"))) or utc_now()

    return TickerSnapshot(
        symbol=symbol,
        observed_at=observed_at,
        mark_price=float_or_none(ticker.get("mark_price")),
        spot_price=float_or_none(ticker.get("spot_price")),
        funding_rate=float_or_none(ticker.get("funding_rate")),
        oi_contracts=float_or_none(ticker.get("oi_contracts")),
        oi_value_usd=float_or_none(ticker.get("oi_value_usd")),
        turnover_usd=float_or_none(ticker.get("turnover_usd")),
        best_bid=float_or_none(quotes.get("best_bid")),
        best_ask=float_or_none(quotes.get("best_ask")),
        raw=json.dumps(ticker, sort_keys=True),
    )


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _fetch_paginated(
    client: DeltaClient,
    *,
    symbol: str,
    request_symbol: str | None = None,
    resolution: str,
    start: datetime,
    end: datetime,
    page_limit: int,
    max_pages: int,
    normalize: Callable[[str, str, Iterable[dict[str, object]]], list[T]],
    get_ts: Callable[[T], datetime],
) -> list[T]:
    """Fetch history backwards because Delta returns the newest page first."""
    if start >= end:
        raise ValueError("start must be before end")
    if page_limit <= 0:
        raise ValueError("page_limit must be positive")

    api_symbol = request_symbol or symbol
    start_epoch = int(start.timestamp())
    cursor_end = int(end.timestamp())
    collected: dict[datetime, T] = {}

    for page in range(max_pages):
        rows = client.get_candles(api_symbol, resolution, start_epoch, cursor_end)
        if not rows:
            break

        page_items = normalize(symbol, resolution, rows)
        if not page_items:
            break

        for item in page_items:
            collected[get_ts(item)] = item

        page_items = sorted(page_items, key=get_ts)
        oldest = get_ts(page_items[0])
        oldest_epoch = int(oldest.timestamp())
        if oldest_epoch <= start_epoch or len(rows) < page_limit:
            break

        next_end = oldest_epoch - 1
        if next_end >= cursor_end:
            logger.warning("pagination stalled for %s %s at %s", symbol, resolution, oldest_epoch)
            break
        cursor_end = next_end
        logger.debug(
            "fetched page %d for %s %s, oldest=%s, total=%d",
            page + 1,
            symbol,
            resolution,
            oldest.isoformat(),
            len(collected),
        )
    else:
        logger.warning("hit max_pages=%d for %s %s", max_pages, symbol, resolution)

    return sorted(collected.values(), key=get_ts)


def fetch_candles_paginated(
    client: DeltaClient,
    *,
    symbol: str,
    resolution: str,
    start: datetime,
    end: datetime,
    page_limit: int = 4000,
    max_pages: int = 1000,
) -> list[Candle]:
    return _fetch_paginated(
        client,
        symbol=symbol,
        resolution=resolution,
        start=start,
        end=end,
        page_limit=page_limit,
        max_pages=max_pages,
        normalize=normalize_candles,
        get_ts=lambda candle: candle.ts,
    )


def fetch_funding_history_paginated(
    client: DeltaClient,
    *,
    symbol: str,
    resolution: str,
    start: datetime,
    end: datetime,
    page_limit: int = 4000,
    max_pages: int = 1000,
) -> list[FundingRate]:
    return _fetch_paginated(
        client,
        symbol=symbol,
        request_symbol=f"FUNDING:{symbol}",
        resolution=resolution,
        start=start,
        end=end,
        page_limit=page_limit,
        max_pages=max_pages,
        normalize=normalize_funding_rates,
        get_ts=lambda rate: rate.ts,
    )


def fetch_open_interest_history_paginated(
    client: DeltaClient,
    *,
    symbol: str,
    resolution: str,
    start: datetime,
    end: datetime,
    page_limit: int = 4000,
    max_pages: int = 1000,
) -> list[OpenInterest]:
    return _fetch_paginated(
        client,
        symbol=symbol,
        request_symbol=f"OI:{symbol}",
        resolution=resolution,
        start=start,
        end=end,
        page_limit=page_limit,
        max_pages=max_pages,
        normalize=normalize_open_interest_rows,
        get_ts=lambda point: point.ts,
    )


class DeltaIngestor:
    def __init__(
        self,
        client: DeltaClient,
        storage: Storage,
        universe: UniverseConfig,
        settings: Settings,
    ) -> None:
        self.client = client
        self.storage = storage
        self.universe = universe
        self.settings = settings

    def ingest_instruments(self, symbols: Sequence[str] | None = None) -> IngestResult:
        wanted = self.resolve_symbols(symbols)
        run_id = self.storage.start_ingest_run(
            dataset="instruments",
            symbol=None,
            resolution=None,
            start_ts=None,
            end_ts=None,
        )
        try:
            products = self.client.get_products()
            selected = [product for product in products if product.get("symbol") in wanted]
            found = {str(product["symbol"]) for product in selected}
            missing = sorted(set(wanted) - found)
            if missing:
                logger.warning("universe symbols not returned by Delta products: %s", missing)

            instruments = [normalize_instrument(product) for product in selected]
            written = self.storage.upsert_instruments(instruments)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            return IngestResult("instruments", None, None, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            raise

    def ingest_tickers(self, symbols: Sequence[str] | None = None) -> list[IngestResult]:
        results: list[IngestResult] = []
        for symbol in self.resolve_symbols(symbols):
            run_id = self.storage.start_ingest_run(
                dataset="tickers",
                symbol=symbol,
                resolution=None,
                start_ts=None,
                end_ts=None,
            )
            try:
                ticker = self.client.get_ticker(symbol)
                snapshot = normalize_ticker(symbol, ticker)
                written = self.storage.insert_ticker_snapshots([snapshot])
                self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
                results.append(IngestResult("tickers", symbol, None, written, "success"))
            except Exception as exc:
                self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
                logger.exception("ticker ingestion failed for %s", symbol)
                results.append(IngestResult("tickers", symbol, None, 0, "failed", str(exc)))
        return results

    def ingest_candles(
        self,
        *,
        symbol: str,
        resolution: str,
        start: datetime,
        end: datetime,
    ) -> IngestResult:
        run_id = self.storage.start_ingest_run(
            dataset="candles",
            symbol=symbol,
            resolution=resolution,
            start_ts=start,
            end_ts=end,
        )
        try:
            candles = fetch_candles_paginated(
                self.client,
                symbol=symbol,
                resolution=resolution,
                start=start,
                end=end,
                page_limit=self.settings.delta_page_limit,
            )
            written = self.storage.upsert_candles(candles)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("%s %s: %d candles", symbol, resolution, written)
            return IngestResult("candles", symbol, resolution, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("candle ingestion failed for %s %s", symbol, resolution)
            return IngestResult("candles", symbol, resolution, 0, "failed", str(exc))

    def ingest_funding(
        self,
        *,
        symbol: str,
        resolution: str,
        start: datetime,
        end: datetime,
    ) -> IngestResult:
        run_id = self.storage.start_ingest_run(
            dataset="funding",
            symbol=symbol,
            resolution=resolution,
            start_ts=start,
            end_ts=end,
        )
        try:
            rates = fetch_funding_history_paginated(
                self.client,
                symbol=symbol,
                resolution=resolution,
                start=start,
                end=end,
                page_limit=self.settings.delta_page_limit,
            )
            written = self.storage.upsert_funding_rates(rates)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("%s %s: %d funding rates", symbol, resolution, written)
            return IngestResult("funding", symbol, resolution, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("funding ingestion failed for %s %s", symbol, resolution)
            return IngestResult("funding", symbol, resolution, 0, "failed", str(exc))

    def ingest_open_interest(
        self,
        *,
        symbol: str,
        resolution: str,
        start: datetime,
        end: datetime,
    ) -> IngestResult:
        run_id = self.storage.start_ingest_run(
            dataset="open_interest",
            symbol=symbol,
            resolution=resolution,
            start_ts=start,
            end_ts=end,
        )
        try:
            points = fetch_open_interest_history_paginated(
                self.client,
                symbol=symbol,
                resolution=resolution,
                start=start,
                end=end,
                page_limit=self.settings.delta_page_limit,
            )
            written = self.storage.upsert_open_interest(points)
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
        unknown = sorted(set(selected_resolutions) - RESOLUTION_SECONDS.keys())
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

        unknown_resolutions = sorted(set(selected_resolutions) - RESOLUTION_SECONDS.keys())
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
