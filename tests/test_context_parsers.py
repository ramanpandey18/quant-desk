from __future__ import annotations

from datetime import UTC, datetime

import pytest

from quant_desk.context.config import DefiLlamaProtocolConfig, FredSeriesConfig, RssFeedConfig
from quant_desk.context.defillama import parse_fees, parse_tvl
from quant_desk.context.fred import parse_fred_csv
from quant_desk.context.news import parse_feed_date, parse_rss
from quant_desk.context.sentiment import parse_fear_greed

PROTOCOL = DefiLlamaProtocolConfig(slug="aave", asset="AAVE")


def test_parse_fred_csv() -> None:
    text = (
        "observation_date,DTWEXBGS\n"
        "2026-01-01,100.5\n"
        "2026-01-02,.\n"
        "2026-01-03,101.25\n"
    )
    points = parse_fred_csv(text, FredSeriesConfig(id="DTWEXBGS", name="Dollar"))
    assert len(points) == 2
    assert points[0].series_id == "fred:DTWEXBGS"
    assert points[-1].value == 101.25


def test_parse_defillama_tvl_and_fees() -> None:
    tvl = parse_tvl(
        {
            "tvl": [
                {"date": 1767225600, "totalLiquidityUSD": 100.0},
                {"date": 1767312000, "totalLiquidityUSD": 110.0},
            ]
        },
        PROTOCOL,
    )
    fees = parse_fees(
        {"totalDataChart": [[1767225600, 10], [1767312000, 12]]},
        PROTOCOL,
    )
    assert [point.value for point in tvl] == [100.0, 110.0]
    assert [point.value for point in fees] == [10.0, 12.0]
    assert tvl[0].series_id == "defillama:aave:tvl"
    assert fees[0].series_id == "defillama:aave:fees"


def test_parse_fear_greed() -> None:
    points = parse_fear_greed(
        {
            "data": [
                {
                    "value": "30",
                    "value_classification": "Fear",
                    "timestamp": "1767225600",
                }
            ]
        }
    )
    assert len(points) == 1
    assert points[0].series_id == "fear_greed"
    assert points[0].value == 30.0


def test_parse_rss_20() -> None:
    xml = """<?xml version="1.0"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>Bitcoin rallies</title>
          <link>https://example.com/a</link>
          <guid>abc-123</guid>
          <pubDate>Wed, 28 Oct 2026 10:00:00 GMT</pubDate>
          <description><![CDATA[<p>BTC moved higher.</p>]]></description>
        </item>
      </channel>
    </rss>"""
    items = parse_rss(xml, RssFeedConfig(name="Example", url="https://example.com/rss"))
    assert len(items) == 1
    assert items[0].title == "Bitcoin rallies"
    assert items[0].link == "https://example.com/a"
    assert items[0].summary == "BTC moved higher."
    assert items[0].published_at == datetime(2026, 10, 28, 10, 0, tzinfo=UTC)


def test_parse_atom() -> None:
    xml = """<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>ETF inflows</title>
        <link href="https://example.com/b" rel="alternate"/>
        <id>tag:example.com,2026:b</id>
        <updated>2026-10-29T08:30:00Z</updated>
        <summary>Strong demand.</summary>
      </entry>
    </feed>"""
    items = parse_rss(xml, RssFeedConfig(name="Atom", url="https://example.com/atom"))
    assert len(items) == 1
    assert items[0].link == "https://example.com/b"
    assert items[0].published_at == datetime(2026, 10, 29, 8, 30, tzinfo=UTC)


def test_parse_feed_date_fallback() -> None:
    assert parse_feed_date("2026-10-29T08:30:00Z") == datetime(
        2026,
        10,
        29,
        8,
        30,
        tzinfo=UTC,
    )
    assert parse_feed_date("not a date") is None


def test_invalid_rss_raises() -> None:
    with pytest.raises(ValueError, match="invalid RSS/Atom XML"):
        parse_rss("<not-xml", RssFeedConfig(name="Bad", url="https://example.com"))
