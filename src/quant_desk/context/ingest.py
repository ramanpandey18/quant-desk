from __future__ import annotations

import logging
from collections.abc import Sequence

from quant_desk.context.client import ContextClient
from quant_desk.context.config import (
    ContextConfig,
    DefiLlamaProtocolConfig,
    FredSeriesConfig,
    RssFeedConfig,
)
from quant_desk.context.defillama import fetch_fees, fetch_tvl
from quant_desk.context.fred import fetch_fred_series
from quant_desk.context.news import fetch_rss
from quant_desk.context.sentiment import fetch_fear_greed
from quant_desk.models import IngestResult
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)


class ContextIngestor:
    def __init__(
        self,
        client: ContextClient,
        storage: Storage,
        config: ContextConfig,
    ) -> None:
        self.client = client
        self.storage = storage
        self.config = config

    def ingest_fred(self, series_ids: Sequence[str] | None = None) -> list[IngestResult]:
        selected = self._select_fred(series_ids)
        results: list[IngestResult] = []
        for series in selected:
            run_id = self.storage.start_ingest_run(
                dataset="fred",
                symbol=series.id,
                resolution=None,
                start_ts=None,
                end_ts=None,
            )
            try:
                points = fetch_fred_series(self.client, series)
                written = self.storage.upsert_context_points(points)
                self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
                logger.info("FRED %s: %d observations", series.id, written)
                results.append(IngestResult("fred", series.id, None, written, "success"))
            except Exception as exc:
                self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
                logger.exception("FRED ingestion failed for %s", series.id)
                results.append(IngestResult("fred", series.id, None, 0, "failed", str(exc)))
        return results

    def ingest_defillama(self, slugs: Sequence[str] | None = None) -> list[IngestResult]:
        selected = self._select_protocols(slugs)
        results: list[IngestResult] = []
        for protocol in selected:
            for metric in protocol.metrics:
                run_id = self.storage.start_ingest_run(
                    dataset="defillama",
                    symbol=protocol.slug,
                    resolution=metric,
                    start_ts=None,
                    end_ts=None,
                )
                try:
                    if metric == "tvl":
                        points = fetch_tvl(self.client, protocol)
                    else:
                        points = fetch_fees(self.client, protocol)
                    written = self.storage.upsert_context_points(points)
                    self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
                    logger.info("DeFiLlama %s %s: %d observations", protocol.slug, metric, written)
                    results.append(
                        IngestResult("defillama", protocol.slug, metric, written, "success")
                    )
                except Exception as exc:
                    self.storage.finish_ingest_run(
                        run_id,
                        rows_written=0,
                        status="failed",
                        error=str(exc),
                    )
                    logger.exception("DeFiLlama ingestion failed for %s %s", protocol.slug, metric)
                    results.append(
                        IngestResult("defillama", protocol.slug, metric, 0, "failed", str(exc))
                    )
        return results

    def ingest_sentiment(self) -> list[IngestResult]:
        if not self.config.fear_greed.enabled:
            return []
        run_id = self.storage.start_ingest_run(
            dataset="sentiment",
            symbol="fear_greed",
            resolution=None,
            start_ts=None,
            end_ts=None,
        )
        try:
            points = fetch_fear_greed(self.client)
            written = self.storage.upsert_context_points(points)
            self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
            logger.info("Fear & Greed: %d observations", written)
            return [IngestResult("sentiment", "fear_greed", None, written, "success")]
        except Exception as exc:
            self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
            logger.exception("Fear & Greed ingestion failed")
            return [IngestResult("sentiment", "fear_greed", None, 0, "failed", str(exc))]

    def ingest_rss(self, feed_names: Sequence[str] | None = None) -> list[IngestResult]:
        selected = self._select_feeds(feed_names)
        results: list[IngestResult] = []
        for feed in selected:
            run_id = self.storage.start_ingest_run(
                dataset="rss",
                symbol=feed.name,
                resolution=None,
                start_ts=None,
                end_ts=None,
            )
            try:
                items = fetch_rss(self.client, feed)
                written = self.storage.upsert_news_items(items)
                self.storage.finish_ingest_run(run_id, rows_written=written, status="success")
                logger.info("RSS %s: %d items", feed.name, written)
                results.append(IngestResult("rss", feed.name, None, written, "success"))
            except Exception as exc:
                self.storage.finish_ingest_run(run_id, rows_written=0, status="failed", error=str(exc))
                logger.exception("RSS ingestion failed for %s", feed.name)
                results.append(IngestResult("rss", feed.name, None, 0, "failed", str(exc)))
        return results

    def ingest_all(self) -> list[IngestResult]:
        return [
            *self.ingest_fred(),
            *self.ingest_defillama(),
            *self.ingest_sentiment(),
            *self.ingest_rss(),
        ]

    def _select_fred(self, series_ids: Sequence[str] | None) -> list[FredSeriesConfig]:
        if not series_ids:
            return self.config.fred
        known = {series.id: series for series in self.config.fred}
        unknown = sorted(set(series_ids) - known.keys())
        if unknown:
            raise ValueError(f"unknown FRED series: {unknown}")
        return [known[series_id] for series_id in dict.fromkeys(series_ids)]

    def _select_protocols(self, slugs: Sequence[str] | None) -> list[DefiLlamaProtocolConfig]:
        if not slugs:
            return self.config.defillama
        known = {protocol.slug: protocol for protocol in self.config.defillama}
        unknown = sorted(set(slugs) - known.keys())
        if unknown:
            raise ValueError(f"unknown DeFiLlama protocols: {unknown}")
        return [known[slug] for slug in dict.fromkeys(slugs)]

    def _select_feeds(self, names: Sequence[str] | None) -> list[RssFeedConfig]:
        if not names:
            return self.config.rss
        known = {feed.name: feed for feed in self.config.rss}
        unknown = sorted(set(names) - known.keys())
        if unknown:
            raise ValueError(f"unknown RSS feeds: {unknown}")
        return [known[name] for name in dict.fromkeys(names)]
