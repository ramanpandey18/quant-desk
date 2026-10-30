from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

from quant_desk.models import ContextPoint, NewsItem
from quant_desk.storage import Storage


def test_context_series_and_news_roundtrip(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        written = storage.upsert_context_points(
            [
                ContextPoint(
                    series_id="fred:DTWEXBGS",
                    category="macro",
                    observation_date=date(2026, 1, 1),
                    value=100.0,
                    source="fred",
                    metadata='{"series_id": "DTWEXBGS"}',
                ),
                ContextPoint(
                    series_id="fred:DTWEXBGS",
                    category="macro",
                    observation_date=date(2026, 1, 2),
                    value=101.0,
                    source="fred",
                    metadata='{"series_id": "DTWEXBGS"}',
                ),
            ]
        )
        assert written == 2
        coverage = storage.context_coverage()
        assert coverage[0]["series_id"] == "fred:DTWEXBGS"
        assert coverage[0]["rows"] == 2

        points = storage.read_context_series("fred:DTWEXBGS")
        assert len(points) == 2
        assert points[-1].value == 101.0

        news_written = storage.upsert_news_items(
            [
                NewsItem(
                    item_id="abc",
                    source="CoinDesk",
                    title="Headline",
                    link="https://example.com/a",
                    published_at=datetime(2026, 10, 29, tzinfo=UTC),
                    summary="Summary",
                )
            ]
        )
        assert news_written == 1
        news = storage.news_coverage()
        assert news[0]["source"] == "CoinDesk"
        assert news[0]["rows"] == 1


def test_context_export(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_context_points(
            [
                ContextPoint(
                    series_id="fear_greed",
                    category="sentiment",
                    observation_date=date(2026, 1, 1),
                    value=30.0,
                    source="alternative_me",
                )
            ]
        )
        paths = storage.export_parquet(tmp_path / "parquet")
        names = {path.name for path in paths}
        assert "context_series.parquet" in names
        assert "news_items.parquet" in names
