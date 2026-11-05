from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

from quant_desk.analysis import analysis_payload, analyze_asset, normalize_asset
from quant_desk.config import SymbolConfig, UniverseConfig
from quant_desk.models import Candle, FeatureValue, LabelValue
from quant_desk.portfolio import RiskConfig
from quant_desk.storage import Storage

START = datetime(2025, 1, 1, tzinfo=UTC)


def _universe() -> UniverseConfig:
    return UniverseConfig(
        name="test",
        timeframes=["1d"],
        symbols=[
            SymbolConfig(
                symbol="BTCUSD",
                asset="BTC",
                tier="A",
                role="core",
                max_equity_pct=15,
            ),
            SymbolConfig(
                symbol="ETHUSD",
                asset="ETH",
                tier="A",
                role="core",
                max_equity_pct=15,
            ),
        ],
    )


def _seed(path: Path) -> Storage:
    storage = Storage(path)
    candles: list[Candle] = []
    features: list[FeatureValue] = []
    labels: list[LabelValue] = []
    for offset, symbol in enumerate(("BTCUSD", "ETHUSD")):
        for index in range(400):
            ts = START + timedelta(days=index)
            close = 100.0 + offset * 10 + math.sin(index / 20)
            candles.append(
                Candle(
                    symbol=symbol,
                    resolution="1d",
                    ts=ts,
                    open=close,
                    high=close + 1,
                    low=close - 1,
                    close=close,
                    volume=100.0,
                )
            )
            for name, value in (
                ("ret_1d", 0.001 * math.sin(index / 10)),
                ("atr_pct_14", 0.02 + 0.001 * math.cos(index / 7)),
                ("ema_trend_20_50", 0.002 * math.sin(index / 15)),
            ):
                features.append(
                    FeatureValue(
                        symbol=symbol,
                        resolution="1d",
                        ts=ts,
                        feature=name,
                        value=value,
                    )
                )
            labels.append(
                LabelValue(
                    symbol=symbol,
                    resolution="1d",
                    ts=ts,
                    horizon_days=7,
                    forward_return=0.01 * math.sin(index / 12),
                )
            )
    storage.upsert_candles(candles)
    storage.upsert_features(features)
    storage.upsert_labels(labels)
    return storage


def test_normalize_asset() -> None:
    assert normalize_asset("btc") == "BTC"
    assert normalize_asset("BTCUSD") == "BTC"
    assert normalize_asset("bitcoin") == "BTC"
    assert normalize_asset("ETH/USD") == "ETH"


def test_analyze_known_symbol(tmp_path: Path) -> None:
    with _seed(tmp_path / "test.duckdb") as storage:
        result = analyze_asset(
            storage,
            _universe(),
            "BTC",
            risk=RiskConfig(),
            min_train_rows=100,
            gbm_iterations=20,
        )

    assert result.status == "ok"
    assert result.symbol == "BTCUSD"
    assert result.in_universe is True
    assert result.tradeable is True
    assert result.watchlist is None
    assert result.decision_ts is not None
    assert result.latest_price is not None
    assert result.train_rows >= 100
    assert len(result.signals) == 1
    assert result.decision_ts <= result.generated_at
    assert result.technicals["ret_1d"] is not None
    assert result.technicals["sma_50"] is not None
    assert result.technicals["sma_200"] is not None
    assert "fundamentals unavailable" in " ".join(result.warnings)

    payload = analysis_payload(result)
    assert payload["symbol"] == "BTCUSD"
    assert payload["status"] == "ok"
    assert payload["signals"][0]["symbol"] == "BTCUSD"
    assert payload["technicals"]["sma_200"] is not None


def test_analyze_unknown_symbol(tmp_path: Path) -> None:
    with _seed(tmp_path / "test.duckdb") as storage:
        result = analyze_asset(storage, _universe(), "PEPE")
    assert result.status == "not_found"
    assert result.symbol is None
    assert result.in_universe is False
    assert result.recommendation is None
    assert result.watchlist is None


def test_analyze_watchlist_is_research_only(tmp_path: Path) -> None:
    with _seed(tmp_path / "test.duckdb") as storage:
        storage.add_watchlist_symbol("SOLUSD", "SOL")
        result = analyze_asset(storage, _universe(), "SOL")
    assert result.status == "insufficient_data"
    assert result.symbol == "SOLUSD"
    assert result.in_universe is False
    assert result.tradeable is False
    assert result.watchlist is not None
    assert any("research only" in warning for warning in result.warnings)
