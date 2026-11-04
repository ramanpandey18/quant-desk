from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from quant_desk.analysis import normalize_asset
from quant_desk.config import Settings, SymbolConfig, UniverseConfig
from quant_desk.constants import VENUE
from quant_desk.features import DEFAULT_HORIZONS, FeatureBuilder, FeatureBuildResult
from quant_desk.http import DeltaClient
from quant_desk.ingestion.delta import DeltaIngestor
from quant_desk.models import IngestResult, QualityIssue, WatchlistEntry, utc_now
from quant_desk.quality import (
    check_storage,
    check_storage_derivatives,
    check_storage_features,
)
from quant_desk.storage import Storage


@dataclass(frozen=True, slots=True)
class DeltaCandidate:
    symbol: str
    asset: str
    description: str | None
    launch_time: str | None


@dataclass
class OnboardResult:
    status: str
    asset: str
    candidate: DeltaCandidate | None
    candidates: list[DeltaCandidate]
    watchlist: WatchlistEntry | None
    ingest_results: list[IngestResult]
    feature_results: list[FeatureBuildResult]
    quality_issues: list[QualityIssue]
    warnings: list[str]


@dataclass
class RefreshResult:
    status: str
    symbol: str | None
    ingest_results: list[IngestResult]
    feature_results: list[FeatureBuildResult]
    warnings: list[str]


def _product_asset(product: dict[str, Any]) -> str | None:
    underlying = product.get("underlying_asset")
    if isinstance(underlying, dict):
        value = underlying.get("symbol")
        if value:
            return str(value)
    return None


def find_delta_candidates(
    client: DeltaClient,
    query: str,
) -> list[DeltaCandidate]:
    requested = normalize_asset(query)
    candidates: list[DeltaCandidate] = []
    for product in client.get_products():
        symbol = str(product.get("symbol") or "").upper()
        if not symbol:
            continue
        underlying = _product_asset(product)
        asset = normalize_asset(underlying or symbol)
        if requested not in (asset, normalize_asset(symbol)):
            continue
        candidates.append(
            DeltaCandidate(
                symbol=symbol,
                asset=asset,
                description=(
                    str(product["description"])
                    if product.get("description") is not None
                    else None
                ),
                launch_time=(
                    str(product["launch_time"])
                    if product.get("launch_time") is not None
                    else None
                ),
            )
        )
    candidates.sort(key=lambda item: (item.symbol != f"{requested}USD", item.symbol))
    return candidates


def select_delta_candidate(
    query: str,
    candidates: list[DeltaCandidate],
) -> DeltaCandidate | None:
    requested = normalize_asset(query)
    exact = [item for item in candidates if item.symbol == f"{requested}USD"]
    if exact:
        return exact[0]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _existing_symbol(universe: UniverseConfig, asset: str) -> SymbolConfig | None:
    for item in universe.symbols:
        if normalize_asset(item.asset) == asset:
            return item
    return None


def _research_universe(
    universe: UniverseConfig,
    symbol: str,
    asset: str,
) -> UniverseConfig:
    if any(item.symbol == symbol for item in universe.symbols):
        return universe
    return UniverseConfig(
        name=f"{universe.name}-research",
        venue=universe.venue,
        timeframes=universe.timeframes,
        symbols=[
            *universe.symbols,
            SymbolConfig(
                symbol=symbol,
                asset=asset,
                tier="C",
                role="watchlist",
                max_equity_pct=3,
                notes="Research-only addition; promote manually after review.",
                enabled=True,
            ),
        ],
    )


def onboard_asset(
    client: DeltaClient,
    storage: Storage,
    universe: UniverseConfig,
    settings: Settings,
    query: str,
    *,
    years: float = 3.0,
) -> OnboardResult:
    if years <= 0:
        raise ValueError("years must be positive")
    asset = normalize_asset(query)
    existing = _existing_symbol(universe, asset)
    if existing is not None:
        return OnboardResult(
            status="already_present",
            asset=asset,
            candidate=None,
            candidates=[],
            watchlist=None,
            ingest_results=[],
            feature_results=[],
            quality_issues=[],
            warnings=[],
        )

    candidates = find_delta_candidates(client, query)
    if not candidates:
        return OnboardResult(
            status="not_listed",
            asset=asset,
            candidate=None,
            candidates=[],
            watchlist=None,
            ingest_results=[],
            feature_results=[],
            quality_issues=[],
            warnings=[f"no live Delta India perpetual found for {asset}"],
        )
    candidate = select_delta_candidate(query, candidates)
    if candidate is None:
        return OnboardResult(
            status="ambiguous",
            asset=asset,
            candidate=None,
            candidates=candidates,
            watchlist=None,
            ingest_results=[],
            feature_results=[],
            quality_issues=[],
            warnings=["multiple Delta contracts matched; rerun with an exact symbol"],
        )

    watchlist = storage.add_watchlist_symbol(
        candidate.symbol,
        candidate.asset,
        source=VENUE,
        notes=f"On-demand research add from Delta contract {candidate.symbol}",
    )
    temporary_universe = _research_universe(
        universe,
        candidate.symbol,
        candidate.asset,
    )

    end = utc_now()
    start = end - timedelta(days=365.25 * years)
    ingestor = DeltaIngestor(client, storage, temporary_universe, settings)
    ingest_results = ingestor.backfill(
        start=start,
        end=end,
        symbols=[candidate.symbol],
        resolutions=universe.timeframes,
    )
    ingest_results.extend(
        ingestor.backfill_derivatives(
            start=start,
            end=end,
            symbols=[candidate.symbol],
            resolutions=universe.timeframes,
        )
    )
    feature_results = FeatureBuilder(
        storage,
        horizons=DEFAULT_HORIZONS,
    ).build(
        symbols=[candidate.symbol],
        resolutions=universe.timeframes,
    )
    quality_issues = [
        *check_storage(
            storage,
            symbols=[candidate.symbol],
            resolutions=universe.timeframes,
        ),
        *check_storage_derivatives(
            storage,
            symbols=[candidate.symbol],
            resolutions=universe.timeframes,
        ),
        *check_storage_features(
            storage,
            symbols=[candidate.symbol],
            resolutions=universe.timeframes,
            expected_horizons=DEFAULT_HORIZONS,
        ),
    ]
    warnings = [
        f"{result.dataset} {result.resolution or '-'} failed: {result.error}"
        for result in ingest_results
        if result.status != "success"
    ]
    warnings.extend(
        f"features {result.resolution or '-'} {result.status}: {result.error}"
        for result in feature_results
        if result.status != "success"
    )
    errors = [issue for issue in quality_issues if issue.severity == "error"]
    warnings.extend(
        f"quality {issue.resolution} {issue.issue_type}: {issue.details}"
        for issue in errors
    )
    return OnboardResult(
        status="added_with_warnings" if warnings else "added",
        asset=asset,
        candidate=candidate,
        candidates=candidates,
        watchlist=watchlist,
        ingest_results=ingest_results,
        feature_results=feature_results,
        quality_issues=quality_issues,
        warnings=warnings,
    )


def refresh_asset_data(
    client: DeltaClient,
    storage: Storage,
    universe: UniverseConfig,
    settings: Settings,
    query: str,
    *,
    days: int = 30,
) -> RefreshResult:
    if days <= 0:
        raise ValueError("refresh days must be positive")
    asset = normalize_asset(query)
    config = _existing_symbol(universe, asset)
    watchlist = next(
        (
            item
            for item in storage.read_watchlist()
            if normalize_asset(item.asset) == asset
        ),
        None,
    )
    if config is None and watchlist is None:
        return RefreshResult(
            status="not_found",
            symbol=None,
            ingest_results=[],
            feature_results=[],
            warnings=[f"{asset} is not in the universe or watchlist"],
        )
    symbol = config.symbol if config is not None else watchlist.symbol
    asset_name = config.asset if config is not None else watchlist.asset
    temporary_universe = _research_universe(universe, symbol, asset_name)

    end = utc_now()
    start = end - timedelta(days=days)
    ingestor = DeltaIngestor(client, storage, temporary_universe, settings)
    ingest_results = ingestor.backfill(
        start=start,
        end=end,
        symbols=[symbol],
        resolutions=universe.timeframes,
    )
    ingest_results.extend(
        ingestor.backfill_derivatives(
            start=start,
            end=end,
            symbols=[symbol],
            resolutions=universe.timeframes,
        )
    )
    feature_results = FeatureBuilder(
        storage,
        horizons=DEFAULT_HORIZONS,
    ).build(
        symbols=[symbol],
        resolutions=universe.timeframes,
    )
    warnings = [
        f"{result.dataset} {result.resolution or '-'} failed: {result.error}"
        for result in ingest_results
        if result.status != "success"
    ]
    warnings.extend(
        f"features {result.resolution or '-'} {result.status}: {result.error}"
        for result in feature_results
        if result.status != "success"
    )
    return RefreshResult(
        status="refreshed_with_warnings" if warnings else "refreshed",
        symbol=symbol,
        ingest_results=ingest_results,
        feature_results=feature_results,
        warnings=warnings,
    )
