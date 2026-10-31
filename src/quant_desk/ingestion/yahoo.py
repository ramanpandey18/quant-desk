from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from quant_desk.config import FallbackConfig, FallbackSymbolConfig
from quant_desk.context.client import ContextClient
from quant_desk.models import Candle, IngestResult, utc_now
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_VENUE = "yahoo"
YAHOO_SOURCE = "yahoo_chart"
MAX_1H_LOOKBACK_DAYS = 720
FOUR_HOURS_SECONDS = 4 * 60 * 60


def _number(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _make_candle(
    *,
    symbol: str,
    resolution: str,
    ts: datetime,
    open_: float | None,
    high: float | None,
    low: float | None,
    close: float | None,
    volume: float | None,
) -> Candle | None:
    prices = (open_, high, low, close)
    if any(price is None or price <= 0 for price in prices):
        return None
    open_value = float(open_)
    high_value = float(high)
    low_value = float(low)
    close_value = float(close)
    if high_value < max(open_value, close_value, low_value) - 1e-9:
        return None
    if low_value > min(open_value, close_value, high_value) + 1e-9:
        return None
    volume_value = max(volume or 0.0, 0.0)
    return Candle(
        symbol=symbol,
        resolution=resolution,
        ts=ts,
        open=open_value,
        high=high_value,
        low=low_value,
        close=close_value,
        volume=volume_value,
        venue=YAHOO_VENUE,
        source=YAHOO_SOURCE,
    )


def parse_yahoo_chart(
    payload: dict[str, object],
    *,
    symbol: str,
    resolution: str,
) -> list[Candle]:
    chart = payload.get("chart")
    if not isinstance(chart, dict):
        raise ValueError("Yahoo payload missing chart")
    if chart.get("error"):
        raise ValueError(f"Yahoo chart error for {symbol}: {chart['error']}")

    results = chart.get("result")
    if not isinstance(results, list) or not results:
        return []
    result = results[0]
    if not isinstance(result, dict):
        return []

    timestamps = result.get("timestamp")
    indicators = result.get("indicators")
    if not isinstance(timestamps, list) or not isinstance(indicators, dict):
        return []
    quotes = indicators.get("quote")
    if not isinstance(quotes, list) or not quotes or not isinstance(quotes[0], dict):
        return []
    quote = quotes[0]
    opens = quote.get("open") if isinstance(quote.get("open"), list) else []
    highs = quote.get("high") if isinstance(quote.get("high"), list) else []
    lows = quote.get("low") if isinstance(quote.get("low"), list) else []
    closes = quote.get("close") if isinstance(quote.get("close"), list) else []
    volumes = quote.get("volume") if isinstance(quote.get("volume"), list) else []

    candles: list[Candle] = []
    for index, raw_ts in enumerate(timestamps):
        try:
            ts = datetime.fromtimestamp(int(raw_ts), tz=UTC)
        except (TypeError, ValueError, OSError):
            continue
        candle = _make_candle(
            symbol=symbol,
            resolution=resolution,
            ts=ts,
            open_=_number(opens[index] if index < len(opens) else None),
            high=_number(highs[index] if index < len(highs) else None),
            low=_number(lows[index] if index < len(lows) else None),
            close=_number(closes[index] if index < len(closes) else None),
            volume=_number(volumes[index] if index < len(volumes) else None),
        )
        if candle is not None:
            candles.append(candle)
    if resolution == "4h":
        return resample_to_4h(candles)
    return sorted(candles, key=lambda candle: candle.ts)


def resample_to_4h(candles: Sequence[Candle]) -> list[Candle]:
    buckets: dict[datetime, list[Candle]] = {}
    for candle in candles:
        epoch = int(candle.ts.timestamp())
        bucket = datetime.fromtimestamp(
            epoch - (epoch % FOUR_HOURS_SECONDS),
            tz=UTC,
        )
        buckets.setdefault(bucket, []).append(candle)

    output: list[Candle] = []
    for bucket, group in sorted(buckets.items()):
        group.sort(key=lambda candle: candle.ts)
        output.append(
            Candle(
                symbol=group[0].symbol,
                resolution="4h",
                ts=bucket,
                open=group[0].open,
                high=max(candle.high for candle in group),
                low=min(candle.low for candle in group),
                close=group[-1].close,
                volume=sum(candle.volume for candle in group),
                venue=YAHOO_VENUE,
                source=YAHOO_SOURCE,
            )
        )
    return output


def _chunk_ranges(
    start: datetime,
    end: datetime,
    *,
    chunk_days: int,
) -> list[tuple[datetime, datetime]]:
    ranges: list[tuple[datetime, datetime]] = []
    cursor = start
    step = timedelta(days=chunk_days)
    while cursor < end:
        chunk_end = min(cursor + step, end)
        ranges.append((cursor, chunk_end))
        cursor = chunk_end
    return ranges


def _fetch_chunk(
    client: ContextClient,
    symbol: FallbackSymbolConfig,
    *,
    start: datetime,
    end: datetime,
    interval: str,
) -> list[Candle]:
    payload = client.get_json(
        YAHOO_CHART_URL.format(symbol=symbol.yahoo),
        params={
            "period1": int(start.timestamp()),
            "period2": int(end.timestamp()),
            "interval": interval,
            "events": "div,splits",
        },
    )
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected Yahoo payload for {symbol.symbol}")
    parse_resolution = "1h" if interval == "1h" else "1d"
    return parse_yahoo_chart(payload, symbol=symbol.symbol, resolution=parse_resolution)


def _dedupe(candles: Sequence[Candle]) -> list[Candle]:
    by_ts = {candle.ts: candle for candle in candles}
    return [by_ts[ts] for ts in sorted(by_ts)]


def fetch_yahoo_candles(
    client: ContextClient,
    symbol: FallbackSymbolConfig,
    *,
    resolution: str,
    start: datetime,
    end: datetime,
) -> list[Candle]:
    if resolution in {"1h", "4h"}:
        floor = utc_now() - timedelta(days=MAX_1H_LOOKBACK_DAYS)
        if start < floor:
            logger.warning(
                "Yahoo 1h history is limited to %d days; clamping %s start from %s to %s",
                MAX_1H_LOOKBACK_DAYS,
                symbol.symbol,
                start.isoformat(),
                floor.isoformat(),
            )
            start = floor
        hourly: list[Candle] = []
        for chunk_start, chunk_end in _chunk_ranges(start, end, chunk_days=60):
            hourly.extend(
                _fetch_chunk(
                    client,
                    symbol,
                    start=chunk_start,
                    end=chunk_end,
                    interval="1h",
                )
            )
        candles = _dedupe(hourly)
        if resolution == "4h":
            return resample_to_4h(candles)
        return candles
    if resolution == "1d":
        daily: list[Candle] = []
        for chunk_start, chunk_end in _chunk_ranges(start, end, chunk_days=180):
            daily.extend(
                _fetch_chunk(
                    client,
                    symbol,
                    start=chunk_start,
                    end=chunk_end,
                    interval="1d",
                )
            )
        return _dedupe(daily)
    raise ValueError(f"unsupported Yahoo resolution: {resolution}")


class YahooIngestor:
    def __init__(
        self,
        client: ContextClient,
        storage: Storage,
        config: FallbackConfig,
    ) -> None:
        self.client = client
        self.storage = storage
        self.config = config

    def ingest_candles(
        self,
        *,
        symbol: str,
        resolution: str,
        start: datetime,
        end: datetime,
    ) -> IngestResult:
        config = self._symbol_config(symbol)
        run_id = self.storage.start_ingest_run(
            dataset="fallback",
            symbol=symbol,
            resolution=resolution,
            start_ts=start,
            end_ts=end,
        )
        try:
            candles = fetch_yahoo_candles(
                self.client,
                config,
                resolution=resolution,
                start=start,
                end=end,
            )
            written = self.storage.upsert_candles(candles)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("Yahoo %s %s: %d candles", symbol, resolution, written)
            return IngestResult("fallback", symbol, resolution, written, "success")
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("Yahoo ingestion failed for %s %s", symbol, resolution)
            return IngestResult("fallback", symbol, resolution, 0, "failed", str(exc))

    def backfill(
        self,
        *,
        start: datetime,
        end: datetime,
        symbols: Sequence[str] | None = None,
        resolutions: Sequence[str] | None = None,
    ) -> list[IngestResult]:
        selected_symbols = self.resolve_symbols(symbols)
        selected_resolutions = list(resolutions or ["4h", "1d"])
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

    def resolve_symbols(self, symbols: Sequence[str] | None) -> list[str]:
        if symbols:
            wanted = list(dict.fromkeys(symbols))
            known = set(self.config.symbol_names)
            unknown = sorted(set(wanted) - known)
            if unknown:
                raise ValueError(f"symbols not in fallback config: {unknown}")
            return wanted
        return self.config.symbol_names

    def _symbol_config(self, symbol: str) -> FallbackSymbolConfig:
        for item in self.config.symbols:
            if item.symbol == symbol:
                return item
        raise ValueError(f"symbol not in fallback config: {symbol}")
