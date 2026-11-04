from __future__ import annotations

from pathlib import Path

from quant_desk.config import Settings, SymbolConfig, UniverseConfig
from quant_desk.features import FeatureBuilder, FeatureBuildResult
from quant_desk.ingestion.delta import DeltaIngestor
from quant_desk.models import IngestResult
from quant_desk.onboarding import (
    DeltaCandidate,
    find_delta_candidates,
    onboard_asset,
    refresh_asset_data,
    select_delta_candidate,
)
from quant_desk.storage import Storage


class FakeClient:
    def __init__(self, products: list[dict[str, object]]) -> None:
        self.products = products

    def get_products(self) -> list[dict[str, object]]:
        return self.products


def _product(symbol: str, asset: str) -> dict[str, object]:
    return {
        "symbol": symbol,
        "underlying_asset": {"symbol": asset},
        "description": f"{asset} perpetual",
        "launch_time": "2025-01-01T00:00:00Z",
    }


def _universe(*symbols: str) -> UniverseConfig:
    return UniverseConfig(
        name="test",
        timeframes=["1d"],
        symbols=[
            SymbolConfig(
                symbol=f"{symbol}USD",
                asset=symbol,
                tier="A",
                role="core",
                max_equity_pct=15,
            )
            for symbol in symbols
        ],
    )


def test_find_delta_candidates_matches_asset() -> None:
    client = FakeClient([_product("PEPEUSD", "PEPE"), _product("BTCUSD", "BTC")])
    candidates = find_delta_candidates(client, "pepe")
    assert [item.symbol for item in candidates] == ["PEPEUSD"]
    assert candidates[0].asset == "PEPE"


def test_select_delta_candidate_prefers_exact_symbol() -> None:
    candidates = [
        DeltaCandidate("1000PEPEUSD", "PEPE", None, None),
        DeltaCandidate("PEPEUSD", "PEPE", None, None),
    ]
    assert select_delta_candidate("PEPE", candidates).symbol == "PEPEUSD"


def test_select_delta_candidate_returns_none_when_ambiguous() -> None:
    candidates = [
        DeltaCandidate("PEPE2USD", "PEPE", None, None),
        DeltaCandidate("PEPE3USD", "PEPE", None, None),
    ]
    assert select_delta_candidate("PEPE", candidates) is None


def test_onboard_already_present(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        result = onboard_asset(
            FakeClient([]),
            storage,
            _universe("BTC"),
            Settings(data_dir=tmp_path),
            "BTC",
        )
    assert result.status == "already_present"
    assert result.candidate is None


def test_onboard_not_listed(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        result = onboard_asset(
            FakeClient([]),
            storage,
            _universe("BTC"),
            Settings(data_dir=tmp_path),
            "PEPE",
        )
        assert result.status == "not_listed"
        assert storage.read_watchlist() == []


def test_onboard_ambiguous_does_not_add(tmp_path: Path) -> None:
    client = FakeClient([_product("PEPE2USD", "PEPE"), _product("PEPE3USD", "PEPE")])
    with Storage(tmp_path / "test.duckdb") as storage:
        result = onboard_asset(
            client,
            storage,
            _universe("BTC"),
            Settings(data_dir=tmp_path),
            "PEPE",
        )
        assert result.status == "ambiguous"
        assert len(result.candidates) == 2
        assert storage.read_watchlist() == []


def test_onboard_adds_watchlist_and_builds_features(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_backfill(self, **kwargs) -> list[IngestResult]:
        return [
            IngestResult(
                dataset="candles",
                symbol="PEPEUSD",
                resolution=kwargs["resolutions"][0],
                rows=100,
                status="success",
            )
        ]

    def fake_build(self, **kwargs) -> list[FeatureBuildResult]:
        return [
            FeatureBuildResult(
                symbol="PEPEUSD",
                resolution=kwargs["resolutions"][0],
                features=100,
                labels=100,
                status="success",
            )
        ]

    monkeypatch.setattr(DeltaIngestor, "backfill", fake_backfill)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", fake_backfill)
    monkeypatch.setattr(FeatureBuilder, "build", fake_build)

    with Storage(tmp_path / "test.duckdb") as storage:
        result = onboard_asset(
            FakeClient([_product("PEPEUSD", "PEPE")]),
            storage,
            _universe("BTC"),
            Settings(data_dir=tmp_path),
            "PEPE",
        )
        entries = storage.read_watchlist("PEPEUSD")

    assert result.status == "added_with_warnings"
    assert result.candidate is not None
    assert result.candidate.symbol == "PEPEUSD"
    assert result.watchlist is not None
    assert result.watchlist.asset == "PEPE"
    assert entries[0].status == "research"


def test_refresh_requires_known_asset(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        result = refresh_asset_data(
            FakeClient([]),
            storage,
            _universe("BTC"),
            Settings(data_dir=tmp_path),
            "PEPE",
        )
    assert result.status == "not_found"
    assert result.symbol is None


def test_refresh_existing_asset(tmp_path: Path, monkeypatch) -> None:
    def fake_backfill(self, **kwargs) -> list[IngestResult]:
        return [
            IngestResult(
                dataset="candles",
                symbol=kwargs["symbols"][0],
                resolution=kwargs["resolutions"][0],
                rows=10,
                status="success",
            )
        ]

    def fake_build(self, **kwargs) -> list[FeatureBuildResult]:
        return [
            FeatureBuildResult(
                symbol=kwargs["symbols"][0],
                resolution=kwargs["resolutions"][0],
                features=10,
                labels=10,
                status="success",
            )
        ]

    monkeypatch.setattr(DeltaIngestor, "backfill", fake_backfill)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", fake_backfill)
    monkeypatch.setattr(FeatureBuilder, "build", fake_build)

    with Storage(tmp_path / "test.duckdb") as storage:
        result = refresh_asset_data(
            FakeClient([]),
            storage,
            _universe("BTC"),
            Settings(data_dir=tmp_path),
            "BTC",
            days=10,
        )
    assert result.status == "refreshed"
    assert result.symbol == "BTCUSD"
