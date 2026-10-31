from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from quant_desk.config import load_fallback_config
from quant_desk.ingestion.yahoo import _chunk_ranges, parse_yahoo_chart

ROOT = Path(__file__).resolve().parents[1]


def _payload() -> dict[str, object]:
    base = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp())
    timestamps = [base + index * 3600 for index in range(8)]
    return {
        "chart": {
            "result": [
                {
                    "timestamp": timestamps,
                    "indicators": {
                        "quote": [
                            {
                                "open": [100 + index for index in range(8)],
                                "high": [101 + index for index in range(8)],
                                "low": [99 + index for index in range(8)],
                                "close": [100.5 + index for index in range(8)],
                                "volume": [10] * 8,
                            }
                        ]
                    },
                }
            ],
            "error": None,
        }
    }


def test_load_project_fallback_config() -> None:
    config = load_fallback_config(ROOT / "configs" / "fallback.yaml")
    assert config.source == "yahoo"
    assert config.symbol_names == ["XAUTUSD", "XMRUSD", "ZECUSD"]


def test_parse_yahoo_hourly() -> None:
    candles = parse_yahoo_chart(_payload(), symbol="ZECUSD", resolution="1h")
    assert len(candles) == 8
    assert candles[0].venue == "yahoo"
    assert candles[0].source == "yahoo_chart"
    assert candles[0].close == 100.5


def test_parse_yahoo_resamples_to_4h() -> None:
    candles = parse_yahoo_chart(_payload(), symbol="ZECUSD", resolution="4h")
    assert len(candles) == 2
    first, second = candles
    assert first.open == 100.0
    assert first.high == 104.0
    assert first.low == 99.0
    assert first.close == 103.5
    assert first.volume == 40.0
    assert second.open == 104.0
    assert second.high == 108.0
    assert second.close == 107.5
    assert first.ts.hour == 0
    assert second.ts.hour == 4


def test_parse_yahoo_skips_missing_rows() -> None:
    payload = _payload()
    result = payload["chart"]["result"][0]  # type: ignore[index]
    result["indicators"]["quote"][0]["close"][0] = None  # type: ignore[index]
    candles = parse_yahoo_chart(payload, symbol="ZECUSD", resolution="1h")
    assert len(candles) == 7


def test_chunk_ranges_splits_long_windows() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = start + timedelta(days=130)
    ranges = _chunk_ranges(start, end, chunk_days=60)
    assert len(ranges) == 3
    assert ranges[0] == (start, start + timedelta(days=60))
    assert ranges[-1][1] == end
    assert all(left < right for left, right in ranges)
