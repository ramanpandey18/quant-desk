from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from quant_desk.config import Settings, UniverseConfig, load_universe

ROOT = Path(__file__).resolve().parents[1]


def test_load_project_universe() -> None:
    universe = load_universe(ROOT / "configs" / "universe.yaml")
    assert universe.name == "delta-india-perps-v1"
    assert len(universe.symbol_names) == 12
    assert "BTCUSD" in universe.symbol_names
    assert "XMRUSD" in universe.symbol_names
    assert universe.timeframes == ["4h", "1d"]


def test_load_crypto_binance_delta_coinbase_universe() -> None:
    universe = load_universe(
        ROOT / "configs" / "universe-crypto-binance-delta-coinbase.yaml"
    )
    assert universe.name == "delta-india-perps-crypto-binance-delta-coinbase-v1"
    assert len(universe.symbol_names) == 6
    assert "BTCUSD" in universe.symbol_names
    assert "BTCUSDT" in universe.symbol_names
    assert "BTC-US" in universe.symbol_names
    assert universe.timeframes == ["4h", "1d"]


def test_duplicate_symbols_are_rejected() -> None:
    with pytest.raises(ValidationError):
        UniverseConfig.model_validate(
            {
                "name": "bad",
                "symbols": [
                    {
                        "symbol": "BTCUSD",
                        "asset": "BTC",
                        "tier": "A",
                        "role": "core",
                        "max_equity_pct": 10,
                    },
                    {
                        "symbol": "BTCUSD",
                        "asset": "BTC",
                        "tier": "A",
                        "role": "core",
                        "max_equity_pct": 10,
                    },
                ],
            }
        )


def test_unsupported_timeframe_is_rejected() -> None:
    with pytest.raises(ValidationError):
        UniverseConfig.model_validate(
            {
                "name": "bad",
                "timeframes": ["2h"],
                "symbols": [
                    {
                        "symbol": "BTCUSD",
                        "asset": "BTC",
                        "tier": "A",
                        "role": "core",
                        "max_equity_pct": 10,
                    }
                ],
            }
        )


def test_settings_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_DESK_DATA_DIR", str(tmp_path / "market-data"))
    settings = Settings()
    assert settings.duckdb_path == tmp_path / "market-data" / "quant_desk.duckdb"
    assert settings.parquet_dir == tmp_path / "market-data" / "parquet"
    settings.prepare_directories()
    assert settings.data_dir.is_dir()
    assert settings.parquet_dir.is_dir()
