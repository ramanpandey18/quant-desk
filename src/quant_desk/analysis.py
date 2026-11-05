from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from typing import Any

from quant_desk.config import SymbolConfig, UniverseConfig
from quant_desk.constants import RESOLUTION_SECONDS
from quant_desk.indicators import SMA_FIELDS, moving_average_snapshot
from quant_desk.modeling import (
    DEFAULT_GBM_ITERATIONS,
    DEFAULT_GBM_LEARNING_RATE,
    DEFAULT_GBM_LEAVES,
)
from quant_desk.models import WatchlistEntry, utc_now
from quant_desk.portfolio import (
    AggregateSignal,
    Recommendation,
    RiskConfig,
    aggregate_signals,
    build_recommendations,
)
from quant_desk.signals import Signal, build_signals
from quant_desk.storage import Storage

ASSET_ALIASES = {
    "BITCOIN": "BTC",
    "DOGECOIN": "DOGE",
    "ETHEREUM": "ETH",
}

TECHNICAL_FEATURES = (
    "ret_1d",
    "ret_3d",
    "ret_7d",
    "ema_gap_20",
    "ema_gap_50",
    "ema_trend_20_50",
    "atr_pct_14",
    "vol_7d",
    "vol_30d",
    "volume_z_30d",
    "range_pct",
    "drawdown_30d",
)

DERIVATIVE_FEATURES = (
    "funding_rate",
    "funding_mean_3d",
    "funding_mean_7d",
    "funding_z_30d",
    "funding_positive_ratio_7d",
    "oi",
    "oi_change_1d",
    "oi_change_3d",
    "oi_change_7d",
    "oi_z_30d",
    "oi_flush_1d",
    "oi_build_1d",
    "oi_price_divergence_3d",
)

MACRO_FEATURES = (
    "dxy",
    "dxy_change_5d",
    "real_yield_10y",
    "real_yield_change_5d",
    "vix",
    "vix_change_5d",
    "spx_ret_5d",
    "credit_spread",
    "credit_spread_change_5d",
)

SENTIMENT_FEATURES = (
    "fear_greed",
    "fear_greed_change_7d",
)

STALE_AFTER = {
    "4h": timedelta(hours=8),
    "1d": timedelta(days=2),
}


@dataclass
class AssetAnalysis:
    query: str
    asset: str
    symbol: str | None
    status: str
    in_universe: bool
    tradeable: bool
    watchlist: WatchlistEntry | None
    generated_at: datetime
    decision_ts: datetime | None
    horizon_days: int
    latest_price: float | None
    train_rows: int
    data_as_of: dict[str, datetime]
    signals: list[Signal]
    aggregate: AggregateSignal | None
    recommendation: Recommendation | None
    technicals: dict[str, float | None]
    derivatives: dict[str, float | None]
    macro: dict[str, float | None]
    sentiment: dict[str, float | None]
    fundamentals: dict[str, object]
    warnings: list[str]
    reasons: list[str]


def normalize_asset(value: str) -> str:
    token = value.strip().upper().replace("/", "").replace("-", "")
    if token.endswith("USD") and len(token) > 3:
        token = token[:-3]
    token = ASSET_ALIASES.get(token, token)
    if not token:
        raise ValueError("asset is required")
    return token


def _match_symbol(universe: UniverseConfig, asset: str) -> SymbolConfig | None:
    for item in universe.symbols:
        if normalize_asset(item.asset) == asset:
            return item
    return None


def _match_watchlist(
    entries: list[WatchlistEntry],
    asset: str,
) -> WatchlistEntry | None:
    for item in entries:
        if normalize_asset(item.asset) == asset:
            return item
    return None


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _feature_values(
    columns: list[str],
    row: tuple[object, ...] | None,
    names: tuple[str, ...],
) -> dict[str, float | None]:
    if row is None:
        return {name: None for name in names}
    index = {name: position for position, name in enumerate(columns)}
    return {
        name: _as_float(row[index[name]]) if name in index else None
        for name in names
    }


def _empty_technicals() -> dict[str, float | None]:
    return {name: None for name in (*TECHNICAL_FEATURES, *SMA_FIELDS)}


def _latest_row(
    columns: list[str],
    rows: list[tuple[object, ...]],
    *,
    symbol: str,
    resolution: str | None = None,
) -> tuple[object, ...] | None:
    symbol_index = columns.index("symbol")
    resolution_index = columns.index("resolution")
    ts_index = columns.index("ts")
    candidates = [
        row
        for row in rows
        if row[symbol_index] == symbol
        and (resolution is None or row[resolution_index] == resolution)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda row: row[ts_index])


def _latest_closed_times(
    columns: list[str],
    rows: list[tuple[object, ...]],
    *,
    symbol: str,
    as_of: datetime,
) -> dict[str, datetime]:
    symbol_index = columns.index("symbol")
    resolution_index = columns.index("resolution")
    ts_index = columns.index("ts")
    latest: dict[str, datetime] = {}
    for row in rows:
        if row[symbol_index] != symbol:
            continue
        ts = row[ts_index]
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        resolution = str(row[resolution_index])
        close = ts + timedelta(seconds=RESOLUTION_SECONDS[resolution])
        if close > as_of:
            continue
        current = latest.get(resolution)
        if current is None or ts > current:
            latest[resolution] = ts
    return latest


def _reason_list(
    aggregate: AggregateSignal | None,
    risk: RiskConfig,
) -> list[str]:
    if aggregate is None:
        return ["no aggregate signal produced"]
    reasons: list[str] = []
    if abs(aggregate.expected_return) < risk.min_expected_return:
        reasons.append("expected return below threshold")
    if aggregate.expected_return >= risk.min_expected_return:
        if aggregate.probability_up < risk.min_probability:
            reasons.append("long probability below threshold")
    elif (
        aggregate.expected_return <= -risk.min_expected_return
        and aggregate.probability_up > 1.0 - risk.min_probability
    ):
        reasons.append("short probability below threshold")
    if aggregate.atr_pct is None:
        reasons.append("ATR unavailable for stop sizing")
    return reasons or ["signal passed thresholds"]


def analyze_asset(
    storage: Storage,
    universe: UniverseConfig,
    query: str,
    *,
    horizon_days: int = 7,
    decision_time_utc: time | None = time(15, 30),
    risk: RiskConfig | None = None,
    min_train_rows: int = 200,
    gbm_iterations: int = DEFAULT_GBM_ITERATIONS,
    gbm_learning_rate: float = DEFAULT_GBM_LEARNING_RATE,
    gbm_leaves: int = DEFAULT_GBM_LEAVES,
    extra_warnings: Sequence[str] = (),
) -> AssetAnalysis:
    asset = normalize_asset(query)
    config = _match_symbol(universe, asset)
    watchlist_entry = _match_watchlist(storage.read_watchlist(), asset)
    if config is None and watchlist_entry is None:
        return AssetAnalysis(
            query=query,
            asset=asset,
            symbol=None,
            status="not_found",
            in_universe=False,
            tradeable=False,
            watchlist=None,
            generated_at=utc_now(),
            decision_ts=None,
            horizon_days=horizon_days,
            latest_price=None,
            train_rows=0,
            data_as_of={},
            signals=[],
            aggregate=None,
            recommendation=None,
            technicals=_empty_technicals(),
            derivatives={name: None for name in DERIVATIVE_FEATURES},
            macro={name: None for name in MACRO_FEATURES},
            sentiment={name: None for name in SENTIMENT_FEATURES},
            fundamentals={
                "status": "unavailable",
                "notes": "No per-asset fundamentals source is configured.",
            },
            warnings=[*extra_warnings, "symbol is not in the universe or watchlist"],
            reasons=["not found"],
        )

    symbol = config.symbol if config is not None else watchlist_entry.symbol
    in_universe = config is not None
    tradeable = bool(config and config.enabled)
    resolutions = list(universe.timeframes)
    train_symbols = list(dict.fromkeys([*universe.symbol_names, symbol]))
    risk = risk or RiskConfig()
    generated_at = utc_now()
    warnings: list[str] = list(extra_warnings)
    if config is None:
        warnings.append("research only: not part of the tradeable universe")
    if not tradeable:
        warnings.append("recommendation is not executable until promoted to tradeable")

    try:
        columns, rows = storage.read_training_dataset(
            symbols=train_symbols,
            resolutions=resolutions,
            horizons=[horizon_days],
        )
    except ValueError as exc:
        analysis = AssetAnalysis(
            query=query,
            asset=asset,
            symbol=symbol,
            status="insufficient_data",
            in_universe=in_universe,
            tradeable=tradeable,
            watchlist=watchlist_entry,
            generated_at=generated_at,
            decision_ts=None,
            horizon_days=horizon_days,
            latest_price=None,
            train_rows=0,
            data_as_of={},
            signals=[],
            aggregate=None,
            recommendation=None,
            technicals=_empty_technicals(),
            derivatives={name: None for name in DERIVATIVE_FEATURES},
            macro={name: None for name in MACRO_FEATURES},
            sentiment={name: None for name in SENTIMENT_FEATURES},
            fundamentals={
                "status": "unavailable",
                "notes": "No per-asset fundamentals source is configured.",
            },
            warnings=[*warnings, str(exc)],
            reasons=["insufficient data"],
        )
        return analysis

    closes = storage.latest_closes(train_symbols, resolutions)
    closed_times = _latest_closed_times(
        columns,
        rows,
        symbol=symbol,
        as_of=generated_at,
    )
    for resolution in resolutions:
        latest = closed_times.get(resolution)
        if latest is None:
            warnings.append(f"missing closed candles for {resolution}")
            continue
        stale_after = STALE_AFTER.get(resolution)
        if stale_after is not None and generated_at - latest > stale_after:
            warnings.append(
                f"{resolution} candles are stale: latest {latest.isoformat()}"
            )

    signals = build_signals(
        columns,
        rows,
        horizon_days=horizon_days,
        decision_time_utc=decision_time_utc,
        min_train_rows=min_train_rows,
        gbm_iterations=gbm_iterations,
        gbm_learning_rate=gbm_learning_rate,
        gbm_leaves=gbm_leaves,
        as_of=generated_at,
    )
    target_signals = [item for item in signals if item.symbol == symbol]
    aggregates = aggregate_signals(target_signals)
    aggregate = aggregates[0] if aggregates else None
    recommendations = (
        build_recommendations(aggregates, closes, risk) if aggregate is not None else []
    )
    recommendation = recommendations[0] if recommendations else None

    snapshot = _latest_row(columns, rows, symbol=symbol, resolution="1d")
    if snapshot is None:
        snapshot = _latest_row(columns, rows, symbol=symbol)
    decision_ts = aggregate.decision_ts if aggregate is not None else None
    if decision_ts is None and snapshot is not None:
        decision_ts = snapshot[columns.index("ts")]

    if not target_signals:
        warnings.append("no target signal produced")
    warnings.append("fundamentals unavailable in the current data stack")
    warnings.append("news is collected globally and not scored per coin")

    technicals = _feature_values(columns, snapshot, TECHNICAL_FEATURES)
    ma_snapshot = moving_average_snapshot(
        storage.read_candles(symbol, "1d"),
        symbol=symbol,
        as_of=decision_ts or generated_at,
    )
    if ma_snapshot is not None:
        technicals.update(ma_snapshot.technicals())

    return AssetAnalysis(
        query=query,
        asset=asset,
        symbol=symbol,
        status="ok" if target_signals else "insufficient_data",
        in_universe=in_universe,
        tradeable=tradeable,
        watchlist=watchlist_entry,
        generated_at=generated_at,
        decision_ts=decision_ts,
        horizon_days=horizon_days,
        latest_price=closes.get((symbol, "1d"))
        or closes.get((symbol, resolutions[0])),
        train_rows=max((item.train_rows for item in target_signals), default=0),
        data_as_of=closed_times,
        signals=target_signals,
        aggregate=aggregate,
        recommendation=recommendation,
        technicals=technicals,
        derivatives=_feature_values(columns, snapshot, DERIVATIVE_FEATURES),
        macro=_feature_values(columns, snapshot, MACRO_FEATURES),
        sentiment=_feature_values(columns, snapshot, SENTIMENT_FEATURES),
        fundamentals={
            "status": "unavailable",
            "notes": "No per-asset fundamentals source is configured.",
        },
        warnings=warnings,
        reasons=(
            [f"{recommendation.side} recommendation passed thresholds"]
            if recommendation is not None
            else _reason_list(aggregate, risk)
        ),
    )


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def analysis_payload(analysis: AssetAnalysis) -> dict[str, Any]:
    return {
        "query": analysis.query,
        "asset": analysis.asset,
        "symbol": analysis.symbol,
        "status": analysis.status,
        "in_universe": analysis.in_universe,
        "tradeable": analysis.tradeable,
        "watchlist": (
            {
                "symbol": analysis.watchlist.symbol,
                "asset": analysis.watchlist.asset,
                "status": analysis.watchlist.status,
                "source": analysis.watchlist.source,
                "notes": analysis.watchlist.notes,
                "added_at": _iso(analysis.watchlist.added_at),
            }
            if analysis.watchlist is not None
            else None
        ),
        "generated_at": _iso(analysis.generated_at),
        "decision_ts": _iso(analysis.decision_ts),
        "horizon_days": analysis.horizon_days,
        "latest_price": analysis.latest_price,
        "train_rows": analysis.train_rows,
        "data_as_of": {
            resolution: _iso(value)
            for resolution, value in sorted(analysis.data_as_of.items())
        },
        "signals": [
            {
                "symbol": signal.symbol,
                "resolution": signal.resolution,
                "decision_ts": _iso(signal.decision_ts),
                "horizon_days": signal.horizon_days,
                "expected_return": signal.expected_return,
                "probability_up": signal.probability_up,
                "atr_pct": signal.atr_pct,
                "train_rows": signal.train_rows,
            }
            for signal in analysis.signals
        ],
        "aggregate": (
            {
                "symbol": analysis.aggregate.symbol,
                "expected_return": analysis.aggregate.expected_return,
                "probability_up": analysis.aggregate.probability_up,
                "atr_pct": analysis.aggregate.atr_pct,
                "decision_ts": _iso(analysis.aggregate.decision_ts),
                "resolutions": list(analysis.aggregate.resolutions),
            }
            if analysis.aggregate is not None
            else None
        ),
        "recommendation": (
            {
                "symbol": analysis.recommendation.symbol,
                "side": analysis.recommendation.side,
                "resolution": analysis.recommendation.resolution,
                "decision_ts": _iso(analysis.recommendation.decision_ts),
                "entry": analysis.recommendation.entry,
                "stop": analysis.recommendation.stop,
                "target": analysis.recommendation.target,
                "stop_pct": analysis.recommendation.stop_pct,
                "target_pct": analysis.recommendation.target_pct,
                "notional": analysis.recommendation.notional,
                "weight": analysis.recommendation.weight,
                "expected_return": analysis.recommendation.expected_return,
                "probability_up": analysis.recommendation.probability_up,
            }
            if analysis.recommendation is not None
            else None
        ),
        "technicals": analysis.technicals,
        "derivatives": analysis.derivatives,
        "macro": analysis.macro,
        "sentiment": analysis.sentiment,
        "fundamentals": analysis.fundamentals,
        "warnings": analysis.warnings,
        "reasons": analysis.reasons,
    }
