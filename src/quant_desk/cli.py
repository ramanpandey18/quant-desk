from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from quant_desk.analysis import (
    AssetAnalysis,
    analysis_payload,
    analyze_asset,
    normalize_asset,
)
from quant_desk.brief import build_market_brief, format_market_brief
from quant_desk.config import Settings, UniverseConfig, load_fallback_config, load_universe
from quant_desk.constants import (
    DEFAULT_PAPER_FEE_BPS,
    DEFAULT_PAPER_SLIPPAGE_BPS,
    SUPPORTED_RESOLUTIONS,
)
from quant_desk.context.client import ContextClient
from quant_desk.context.config import load_context_config
from quant_desk.context.ingest import ContextIngestor
from quant_desk.diagnostics import FeatureDiagnostic, feature_diagnostics
from quant_desk.features import DEFAULT_HORIZONS, FeatureBuilder, FeatureBuildResult
from quant_desk.http import BinanceClient, CoinbaseClient, DeltaClient
from quant_desk.ingestion.binance import BinanceIngestor
from quant_desk.ingestion.coinbase import CoinbaseIngestor
from quant_desk.ingestion.delta import DeltaIngestor
from quant_desk.ingestion.yahoo import YahooIngestor
from quant_desk.logging import configure_logging
from quant_desk.modeling import (
    BASELINES,
    DEFAULT_GBM_ITERATIONS,
    DEFAULT_GBM_LEARNING_RATE,
    DEFAULT_GBM_LEAVES,
    DEFAULT_RIDGE_ALPHA,
    Evaluation,
    evaluate_walk_forward,
)
from quant_desk.models import IngestResult, PaperRecommendation, utc_now
from quant_desk.nightly import (
    NightlyLockError,
    NightlyResult,
    nightly_lock,
    run_nightly,
)
from quant_desk.notifications import (
    format_nightly_summary,
    format_recommendations,
    send_telegram,
)
from quant_desk.onboarding import (
    OnboardResult,
    onboard_asset,
    refresh_asset_data,
)
from quant_desk.paper import (
    build_paper_report,
    evaluate_open_recommendations,
    summarize_paper,
)
from quant_desk.portfolio import (
    Recommendation,
    RiskConfig,
    aggregate_signals,
    build_recommendations,
)
from quant_desk.quality import (
    check_storage,
    check_storage_derivatives,
    check_storage_features,
)
from quant_desk.readiness import check_nightly_readiness
from quant_desk.signals import Signal, build_signals
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)


def parse_when(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_decision_time(value: str) -> time | None:
    if value.lower() == "all":
        return None
    try:
        hour_text, minute_text = value.split(":", 1)
        hour, minute = int(hour_text), int(minute_text)
    except ValueError as exc:
        raise ValueError("decision time must be HH:MM or 'all'") from exc
    if not 0 <= hour < 24 or not 0 <= minute < 60:
        raise ValueError("decision time must be HH:MM or 'all'")
    local = datetime(2026, 1, 1, hour, minute, tzinfo=ZoneInfo("Asia/Kolkata"))
    utc_value = local.astimezone(UTC)
    return time(utc_value.hour, utc_value.minute)


def resolve_window(
    *,
    start: str | None,
    end: str | None,
    years: float,
) -> tuple[datetime, datetime]:
    end_dt = parse_when(end) if end else utc_now()
    start_dt = parse_when(start) if start else end_dt - timedelta(days=365.25 * years)
    if start_dt >= end_dt:
        raise ValueError("start must be before end")
    return start_dt, end_dt


def _settings_from_args(args: argparse.Namespace) -> Settings:
    overrides: dict[str, object] = {}
    if getattr(args, "data_dir", None):
        overrides["data_dir"] = Path(args.data_dir)
    if getattr(args, "log_level", None):
        overrides["log_level"] = args.log_level
    settings = Settings(**overrides)
    settings.prepare_directories()
    return settings


def _print_results(results: Sequence[IngestResult]) -> int:
    failures = 0
    for result in results:
        if result.status != "success":
            failures += 1
        print(
            f"{result.status:7} {result.dataset:11} {result.symbol or '-':16} "
            f"{result.resolution or '-':4} {result.rows:8d} {result.error or ''}"
        )
    return failures


def _cmd_init_db(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path) as storage:
        print(f"initialized {storage.path}")
    return 0


def _print_coverage_rows(rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        print("  no data")
        return
    print(f"{'VENUE':12} {'SYMBOL':10} {'RES':4} {'ROWS':>8}  {'FIRST':19}  {'LAST':19}")
    for row in rows:
        first_ts = row["first_ts"]
        last_ts = row["last_ts"]
        first = first_ts.strftime("%Y-%m-%d %H:%M:%S") if isinstance(first_ts, datetime) else "-"
        last = last_ts.strftime("%Y-%m-%d %H:%M:%S") if isinstance(last_ts, datetime) else "-"
        print(
            f"{row['venue']:12} {row['symbol']:10} {row['resolution']:4} "
            f"{row['rows']:8d}  {first:19}  {last:19}"
        )


def _print_feature_coverage(rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        print("  no data")
        return
    print(f"{'SYMBOL':10} {'RES':4} {'ROWS':>8} {'FEATURES':>8}  {'FIRST':19}  {'LAST':19}")
    for row in rows:
        first_ts = row["first_ts"]
        last_ts = row["last_ts"]
        first = first_ts.strftime("%Y-%m-%d %H:%M:%S") if isinstance(first_ts, datetime) else "-"
        last = last_ts.strftime("%Y-%m-%d %H:%M:%S") if isinstance(last_ts, datetime) else "-"
        print(
            f"{row['symbol']:10} {row['resolution']:4} {row['rows']:8d} "
            f"{row['features']:8d}  {first:19}  {last:19}"
        )


def _print_label_coverage(rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        print("  no data")
        return
    print(f"{'SYMBOL':10} {'RES':4} {'DAYS':>4} {'ROWS':>8}  {'FIRST':19}  {'LAST':19}")
    for row in rows:
        first_ts = row["first_ts"]
        last_ts = row["last_ts"]
        first = first_ts.strftime("%Y-%m-%d %H:%M:%S") if isinstance(first_ts, datetime) else "-"
        last = last_ts.strftime("%Y-%m-%d %H:%M:%S") if isinstance(last_ts, datetime) else "-"
        print(
            f"{row['symbol']:10} {row['resolution']:4} {row['horizon_days']:4d} "
            f"{row['rows']:8d}  {first:19}  {last:19}"
        )


def _cmd_coverage(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path, read_only=True) as storage:
        candles = storage.coverage()
        funding = storage.funding_coverage()
        open_interest = storage.open_interest_coverage()
        features = storage.feature_coverage()
        labels = storage.label_coverage()
    if not any((candles, funding, open_interest, features, labels)):
        print("no data")
        return 0
    for title, rows in (
        ("CANDLES", candles),
        ("FUNDING RATES", funding),
        ("OPEN INTEREST", open_interest),
    ):
        print(title)
        _print_coverage_rows(rows)
        print()
    print("FEATURES")
    _print_feature_coverage(features)
    print()
    print("LABELS")
    _print_label_coverage(labels)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path, read_only=True) as storage:
        paths = storage.export_parquet(settings.parquet_dir)
    for path in paths:
        print(path)
    return 0


def _venue_for_symbols(universe: UniverseConfig, symbols: Sequence[str] | None) -> str:
    selected: dict[str, str] = {}
    for item in universe.symbols:
        if item.enabled:
            selected[item.symbol] = item.venue
    names: set[str] = set(selected) if symbols is None else {name for name in symbols if name in selected}
    if not names:
        return universe.venue
    venues = {selected[name] for name in names}
    if len(venues) > 1:
        raise ValueError(f"symbols span multiple venues: {sorted(venues)}")
    return next(iter(venues))


def _client_for(settings: Settings, venue: str) -> DeltaClient | BinanceClient | CoinbaseClient:
    if venue == "binance":
        return BinanceClient(
            "https://fapi.binance.com",
            timeout_seconds=settings.delta_timeout_seconds,
            max_retries=settings.delta_max_retries,
            pause_seconds=settings.delta_request_pause_seconds,
            user_agent=settings.user_agent,
        )
    if venue == "coinbase":
        return CoinbaseClient(
            "https://api.exchange.coinbase.com",
            timeout_seconds=settings.delta_timeout_seconds,
            max_retries=settings.delta_max_retries,
            pause_seconds=settings.delta_request_pause_seconds,
            user_agent=settings.user_agent,
        )
    return DeltaClient(
        settings.delta_base_url,
        timeout_seconds=settings.delta_timeout_seconds,
        max_retries=settings.delta_max_retries,
        pause_seconds=settings.delta_request_pause_seconds,
        user_agent=settings.user_agent,
    )


def _ingestor_for(
    client: DeltaClient | BinanceClient | CoinbaseClient,
    storage: Storage,
    universe: UniverseConfig,
    settings: Settings,
    symbols: Sequence[str] | None,
) -> DeltaIngestor | BinanceIngestor | CoinbaseIngestor:
    venue = _venue_for_symbols(universe, symbols)
    if venue == "binance":
        return BinanceIngestor(client, storage, universe, settings)
    if venue == "coinbase":
        return CoinbaseIngestor(client, storage, universe, settings)
    return DeltaIngestor(client, storage, universe, settings)


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(args.config)

    if args.dataset == "candles":
        start_dt, end_dt = resolve_window(start=args.start, end=args.end, years=args.years)
        with Storage(settings.duckdb_path) as storage:
            client = _client_for(settings, _venue_for_symbols(universe, args.symbols))
            with client:
                ingestor = _ingestor_for(client, storage, universe, settings, args.symbols)
                results = [
                    ingestor.ingest_candles(
                        symbol=symbol,
                        resolution=args.resolution,
                        start=start_dt,
                        end=end_dt,
                    )
                    for symbol in ingestor.resolve_symbols(args.symbols)
                ]
        return 1 if _print_results(results) else 0

    with (
        DeltaClient(
            settings.delta_base_url,
            timeout_seconds=settings.delta_timeout_seconds,
            max_retries=settings.delta_max_retries,
            pause_seconds=settings.delta_request_pause_seconds,
            user_agent=settings.user_agent,
        ) as client,
        Storage(settings.duckdb_path) as storage,
    ):
        ingestor = DeltaIngestor(client, storage, universe, settings)
        if args.dataset == "instruments":
            results = [ingestor.ingest_instruments(args.symbols)]
        else:
            results = ingestor.ingest_tickers(args.symbols)
    return 1 if _print_results(results) else 0


def _cmd_backfill(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(args.config)
    start_dt, end_dt = resolve_window(start=args.start, end=args.end, years=args.years)
    with Storage(settings.duckdb_path) as storage:
        client = _client_for(settings, _venue_for_symbols(universe, args.symbols))
        with client:
            ingestor = _ingestor_for(client, storage, universe, settings, args.symbols)
            results = ingestor.backfill(
                start=start_dt,
                end=end_dt,
                symbols=args.symbols,
                resolutions=args.resolutions,
            )
    print(f"window: {start_dt.isoformat()} -> {end_dt.isoformat()}")
    return 1 if _print_results(results) else 0


def _cmd_derivatives(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(args.config)
    start_dt, end_dt = resolve_window(start=args.start, end=args.end, years=args.years)
    with Storage(settings.duckdb_path) as storage:
        client = _client_for(settings, _venue_for_symbols(universe, args.symbols))
        with client:
            ingestor = _ingestor_for(client, storage, universe, settings, args.symbols)
            results = ingestor.backfill_derivatives(
                start=start_dt,
                end=end_dt,
                symbols=args.symbols,
                resolutions=args.resolutions,
                categories=args.categories,
            )
    print(f"window: {start_dt.isoformat()} -> {end_dt.isoformat()}")
    return 1 if _print_results(results) else 0


def _cmd_features(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    symbols = args.symbols or universe.symbol_names
    resolutions = args.resolutions or universe.timeframes
    with Storage(settings.duckdb_path) as storage:
        results = FeatureBuilder(storage, horizons=args.horizons).build(
            symbols=symbols,
            resolutions=resolutions,
        )
    failures = 0
    for result in results:
        if result.status != "success":
            failures += 1
        _print_feature_result(result)
    return 1 if failures else 0


def _print_feature_result(result: FeatureBuildResult) -> None:
    print(
        f"{result.status:7} {result.symbol:10} {result.resolution:4} "
        f"{result.features:8d} features {result.labels:8d} labels {result.error or ''}"
    )


def _cmd_dataset(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    output = Path(args.output) if args.output else settings.parquet_dir / "training_dataset.parquet"
    with Storage(settings.duckdb_path, read_only=True) as storage:
        path = storage.export_training_dataset(
            output,
            symbols=args.symbols,
            resolutions=args.resolutions,
            horizons=args.horizons,
        )
    print(path)
    return 0


def _format_metric(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _print_evaluations(results: Sequence[Evaluation]) -> None:
    print(
        f"{'FOLD':4} {'BASELINE':9} {'TRAIN':>8} {'TEST':>8} "
        f"{'MAE':>8} {'RMSE':>8} {'DIR':>8} {'IC':>8} {'RANK_IC':>8}"
    )
    for result in results:
        fold = "ALL" if result.fold is None else str(result.fold)
        print(
            f"{fold:4} {result.baseline:9} {result.train_rows:8d} {result.test_rows:8d} "
            f"{_format_metric(result.mae):>8} {_format_metric(result.rmse):>8} "
            f"{_format_metric(result.direction_accuracy):>8} "
            f"{_format_metric(result.ic):>8} {_format_metric(result.rank_ic):>8}"
        )


def _cmd_evaluate(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    symbols = args.symbols or universe.symbol_names
    resolutions = args.resolutions or universe.timeframes
    with Storage(settings.duckdb_path, read_only=True) as storage:
        columns, rows = storage.read_training_dataset(
            symbols=symbols,
            resolutions=resolutions,
            horizons=[args.horizon],
        )
    results = evaluate_walk_forward(
        columns,
        rows,
        horizon_days=args.horizon,
        n_folds=args.n_folds,
        test_days=args.test_days,
        min_train_days=args.min_train_days,
        baselines=args.baselines,
        decision_time_utc=args.decision_time,
        ridge_alpha=args.ridge_alpha,
        gbm_iterations=args.gbm_iterations,
        gbm_learning_rate=args.gbm_learning_rate,
        gbm_leaves=args.gbm_leaves,
    )
    if not results:
        print("no evaluation folds produced")
        return 1
    _print_evaluations(results)
    return 0


def _print_diagnostics(results: Sequence[FeatureDiagnostic]) -> None:
    print(
        f"{'FEATURE':28} {'ROWS':>7} {'COVER':>7} "
        f"{'XS_IC':>8} {'XS_STD':>8} {'XS_SIGN':>8} "
        f"{'TS_IC':>8} {'TS_STD':>8} {'TS_SIGN':>8}"
    )
    for result in results:
        print(
            f"{result.feature:28} {result.samples:7d} {result.coverage:7.3f} "
            f"{_format_metric(result.cross_sectional_ic):>8} "
            f"{_format_metric(result.cross_sectional_std):>8} "
            f"{_format_metric(result.cross_sectional_sign):>8} "
            f"{_format_metric(result.time_series_ic):>8} "
            f"{_format_metric(result.time_series_std):>8} "
            f"{_format_metric(result.time_series_sign):>8}"
        )


def _cmd_diagnostics(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    symbols = args.symbols or universe.symbol_names
    resolutions = args.resolutions or universe.timeframes
    with Storage(settings.duckdb_path, read_only=True) as storage:
        columns, rows = storage.read_training_dataset(
            symbols=symbols,
            resolutions=resolutions,
            horizons=[args.horizon],
        )
    diagnostics = feature_diagnostics(
        columns,
        rows,
        horizon_days=args.horizon,
        decision_time_utc=args.decision_time,
        min_obs=args.min_obs,
    )
    if not diagnostics:
        print("no diagnostics produced")
        return 1
    diagnostics.sort(
        key=lambda result: (
            abs(result.cross_sectional_ic) if result.cross_sectional_ic is not None else -1.0
        ),
        reverse=True,
    )
    if args.top > 0:
        diagnostics = diagnostics[: args.top]
    _print_diagnostics(diagnostics)
    return 0


def _print_signals(signals: Sequence[Signal]) -> None:
    print(
        f"{'SYMBOL':10} {'RES':4} {'DECISION':19} {'H':>2} "
        f"{'EXPECTED':>10} {'PROB_UP':>8} {'TRAIN':>7}"
    )
    for signal in signals:
        print(
            f"{signal.symbol:10} {signal.resolution:4} "
            f"{signal.decision_ts.strftime('%Y-%m-%d %H:%M:%S'):19} "
            f"{signal.horizon_days:2d} {signal.expected_return:10.4f} "
            f"{signal.probability_up:8.3f} {signal.train_rows:7d}"
        )


def _cmd_signals(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    symbols = args.symbols or universe.symbol_names
    resolutions = args.resolutions or universe.timeframes
    with Storage(settings.duckdb_path, read_only=True) as storage:
        columns, rows = storage.read_training_dataset(
            symbols=symbols,
            resolutions=resolutions,
            horizons=[args.horizon],
        )
    signals = build_signals(
        columns,
        rows,
        horizon_days=args.horizon,
        decision_time_utc=args.decision_time,
        min_train_rows=args.min_train_rows,
        gbm_iterations=args.gbm_iterations,
        gbm_learning_rate=args.gbm_learning_rate,
        gbm_leaves=args.gbm_leaves,
        as_of=utc_now(),
    )
    if not signals:
        print("no signals produced")
        return 1
    signals.sort(key=lambda signal: signal.expected_return, reverse=True)
    _print_signals(signals)
    return 0


def recommendation_payload(
    recommendations: Sequence[Recommendation],
    *,
    horizon_days: int,
    capital: float,
    status: str = "ok",
) -> dict[str, object]:
    decision_ts = recommendations[0].decision_ts if recommendations else None
    return {
        "status": status,
        "generated_at": utc_now().isoformat(),
        "decision_ts": decision_ts.isoformat() if decision_ts else None,
        "horizon_days": horizon_days,
        "capital": capital,
        "no_trade": not recommendations,
        "recommendations": [
            {
                "symbol": item.symbol,
                "side": item.side,
                "resolution": item.resolution,
                "entry": item.entry,
                "stop": item.stop,
                "target": item.target,
                "stop_pct": item.stop_pct,
                "target_pct": item.target_pct,
                "notional": item.notional,
                "weight": item.weight,
                "expected_return": item.expected_return,
                "probability_up": item.probability_up,
            }
            for item in recommendations
        ],
    }


def _print_recommendations(recommendations: Sequence[Recommendation]) -> None:
    print(
        f"{'SYMBOL':10} {'SIDE':5} {'RES':4} {'ENTRY':>10} {'STOP':>10} "
        f"{'TARGET':>10} {'STOP%':>7} {'NOTIONAL':>10} {'WEIGHT':>7} "
        f"{'EXPECTED':>10} {'PROB_UP':>8}"
    )
    for recommendation in recommendations:
        print(
            f"{recommendation.symbol:10} {recommendation.side:5} "
            f"{recommendation.resolution:4} {recommendation.entry:10.2f} "
            f"{recommendation.stop:10.2f} {recommendation.target:10.2f} "
            f"{recommendation.stop_pct:7.3f} {recommendation.notional:10.2f} "
            f"{recommendation.weight:7.3f} {recommendation.expected_return:10.4f} "
            f"{recommendation.probability_up:8.3f}"
        )


def _send_telegram_text(settings: Settings, text: str, *, quiet: bool = False) -> int:
    stream = sys.stderr if quiet else sys.stdout
    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        print("telegram is not configured", file=stream)
        return 1
    try:
        send_telegram(
            text,
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            api_base_url=settings.telegram_api_base_url,
            timeout_seconds=settings.telegram_timeout_seconds,
        )
    except (httpx.HTTPError, ValueError) as exc:
        print(f"telegram notification failed: {exc}", file=stream)
        return 1
    print("telegram notification sent", file=stream)
    return 0


def _notify_recommendations(
    settings: Settings,
    recommendations: Sequence[Recommendation],
    *,
    horizon_days: int,
    quiet: bool = False,
) -> int:
    text = format_recommendations(
        recommendations,
        title=f"Quant Desk {horizon_days}d recommendations",
    )
    return _send_telegram_text(settings, text, quiet=quiet)


def _cmd_recommend(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    symbols = args.symbols or universe.symbol_names
    resolutions = args.resolutions or universe.timeframes
    with Storage(settings.duckdb_path, read_only=True) as storage:
        columns, rows = storage.read_training_dataset(
            symbols=symbols,
            resolutions=resolutions,
            horizons=[args.horizon],
        )
        closes = storage.latest_closes(symbols, resolutions)

    signals = build_signals(
        columns,
        rows,
        horizon_days=args.horizon,
        decision_time_utc=args.decision_time,
        min_train_rows=args.min_train_rows,
        gbm_iterations=args.gbm_iterations,
        gbm_learning_rate=args.gbm_learning_rate,
        gbm_leaves=args.gbm_leaves,
        as_of=utc_now(),
    )
    if not signals:
        if args.json:
            print(
                json.dumps(
                    recommendation_payload(
                        [],
                        horizon_days=args.horizon,
                        capital=args.capital,
                        status="no_signals",
                    ),
                    sort_keys=True,
                )
            )
        else:
            print("no signals produced")
        return 1

    config = RiskConfig(
        capital=args.capital,
        deployment_fraction=args.deployment,
        max_positions=args.max_positions,
        max_asset_fraction=args.max_asset_fraction,
        max_total_loss_fraction=args.max_total_loss,
        min_expected_return=args.min_expected_return,
        min_probability=args.min_probability,
        atr_stop_multiple=args.atr_stop_multiple,
        min_stop_pct=args.min_stop_pct,
        max_stop_pct=args.max_stop_pct,
    )
    recommendations = build_recommendations(
        aggregate_signals(signals),
        closes,
        config,
    )
    saved = 0
    if args.save and recommendations:
        with Storage(settings.duckdb_path) as storage:
            saved = storage.save_paper_recommendations(
                recommendations,
                horizon_days=args.horizon,
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
            )
    if args.notify:
        notify_status = _notify_recommendations(
            settings,
            recommendations,
            horizon_days=args.horizon,
            quiet=args.json,
        )
    else:
        notify_status = 0
    if args.json:
        print(
            json.dumps(
                recommendation_payload(
                    recommendations,
                    horizon_days=args.horizon,
                    capital=args.capital,
                ),
                sort_keys=True,
            )
        )
        return notify_status
    if not recommendations:
        print("no recommendations: thresholds not met")
        return notify_status
    if args.save:
        print(f"saved {saved} recommendations to paper journal")
    _print_recommendations(recommendations)
    return notify_status


def _format_optional(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _print_analysis(analysis: AssetAnalysis) -> None:
    symbol = analysis.symbol or analysis.asset
    print(
        f"{symbol} ({analysis.asset}) | status={analysis.status} | "
        f"universe={analysis.in_universe} | tradeable={analysis.tradeable}"
    )
    if analysis.watchlist is not None:
        print(f"watchlist={analysis.watchlist.status}: {analysis.watchlist.symbol}")
    print(
        f"decision={analysis.decision_ts.isoformat() if analysis.decision_ts else '-'} | "
        f"horizon={analysis.horizon_days}d | "
        f"price={_format_optional(analysis.latest_price, 2)}"
    )
    if analysis.data_as_of:
        freshness = ", ".join(
            f"{resolution}={value.isoformat()}"
            for resolution, value in sorted(analysis.data_as_of.items())
        )
        print(f"data_as_of: {freshness}")
    if analysis.signals:
        print(f"\n{'RES':4} {'DECISION':20} {'EXPECTED':>10} {'PROB_UP':>8} {'TRAIN':>8}")
        for signal in analysis.signals:
            print(
                f"{signal.resolution:4} {signal.decision_ts:%Y-%m-%d %H:%M} "
                f"{signal.expected_return:10.4f} {signal.probability_up:8.3f} "
                f"{signal.train_rows:8d}"
            )
    if analysis.aggregate is not None:
        print(
            f"\nblend: expected={analysis.aggregate.expected_return:.2%} "
            f"prob_up={analysis.aggregate.probability_up:.1%} "
            f"atr={_format_optional(analysis.aggregate.atr_pct)}"
        )
    print("\nrecommendation:")
    if analysis.recommendation is not None:
        item = analysis.recommendation
        print(
            f"  {item.side.upper()} {item.symbol} {item.resolution} "
            f"entry={item.entry:.2f} stop={item.stop:.2f} target={item.target:.2f}"
        )
        print(
            f"  stop={item.stop_pct:.2%} target={item.target_pct:.2%} "
            f"notional={item.notional:.2f} weight={item.weight:.2%} "
            f"expected={item.expected_return:.2%} prob_up={item.probability_up:.1%}"
        )
    else:
        for reason in analysis.reasons:
            print(f"  no trade: {reason}")

    for title, values in (
        ("technicals", analysis.technicals),
        ("derivatives", analysis.derivatives),
        ("macro", analysis.macro),
        ("sentiment", analysis.sentiment),
    ):
        print(f"\n{title}:")
        for name, value in values.items():
            print(f"  {name:26} {_format_optional(value)}")

    print(
        f"\nfundamentals: {analysis.fundamentals.get('status', 'unavailable')} "
        f"({analysis.fundamentals.get('notes', '')})"
    )
    if analysis.warnings:
        print("\nwarnings:")
        for warning in analysis.warnings:
            print(f"  - {warning}")


def _risk_config_from_args(args: argparse.Namespace) -> RiskConfig:
    return RiskConfig(
        capital=args.capital,
        deployment_fraction=args.deployment,
        max_positions=args.max_positions,
        max_asset_fraction=args.max_asset_fraction,
        max_total_loss_fraction=args.max_total_loss,
        min_expected_return=args.min_expected_return,
        min_probability=args.min_probability,
        atr_stop_multiple=args.atr_stop_multiple,
        min_stop_pct=args.min_stop_pct,
        max_stop_pct=args.max_stop_pct,
    )


def _onboard_payload(result: OnboardResult) -> dict[str, object]:
    return {
        "status": result.status,
        "asset": result.asset,
        "candidate": (
            {
                "symbol": result.candidate.symbol,
                "asset": result.candidate.asset,
                "description": result.candidate.description,
                "launch_time": result.candidate.launch_time,
            }
            if result.candidate is not None
            else None
        ),
        "candidates": [
            {
                "symbol": candidate.symbol,
                "asset": candidate.asset,
                "description": candidate.description,
                "launch_time": candidate.launch_time,
            }
            for candidate in result.candidates
        ],
        "warnings": result.warnings,
    }


def _cmd_analyze(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    extra_warnings: list[str] = []
    if args.add:
        with (
            DeltaClient(
                settings.delta_base_url,
                timeout_seconds=settings.delta_timeout_seconds,
                max_retries=settings.delta_max_retries,
                pause_seconds=settings.delta_request_pause_seconds,
                user_agent=settings.user_agent,
            ) as client,
            Storage(settings.duckdb_path) as storage,
        ):
            onboarding = onboard_asset(
                client,
                storage,
                universe,
                settings,
                args.asset,
                years=args.years,
            )
        if onboarding.status in ("not_listed", "ambiguous"):
            if args.json:
                print(json.dumps(_onboard_payload(onboarding), sort_keys=True))
            else:
                for warning in onboarding.warnings:
                    print(warning)
                for candidate in onboarding.candidates:
                    print(f"  candidate: {candidate.symbol} ({candidate.asset})")
            return 1
        extra_warnings = list(onboarding.warnings)
        if not args.json and onboarding.status.startswith("added"):
            assert onboarding.candidate is not None
            print(
                f"watchlist: added {onboarding.candidate.symbol} "
                f"({onboarding.watchlist.status if onboarding.watchlist else 'research'})"
            )
        elif args.json and onboarding.status.startswith("added"):
            assert onboarding.candidate is not None
            print(
                f"watchlist: added {onboarding.candidate.symbol}",
                file=sys.stderr,
            )

    if args.refresh:
        with (
            DeltaClient(
                settings.delta_base_url,
                timeout_seconds=settings.delta_timeout_seconds,
                max_retries=settings.delta_max_retries,
                pause_seconds=settings.delta_request_pause_seconds,
                user_agent=settings.user_agent,
            ) as client,
            Storage(settings.duckdb_path) as storage,
        ):
            refreshed = refresh_asset_data(
                client,
                storage,
                universe,
                settings,
                args.asset,
                days=args.refresh_days,
            )
        if refreshed.status == "not_found":
            if args.json:
                print(
                    json.dumps(
                        {
                            "status": "not_found",
                            "asset": normalize_asset(args.asset),
                            "warnings": refreshed.warnings,
                        },
                        sort_keys=True,
                    )
                )
            else:
                for warning in refreshed.warnings:
                    print(warning)
            return 1
        extra_warnings.extend(refreshed.warnings)
        message = f"refreshed {refreshed.symbol} ({refreshed.status})"
        print(message, file=sys.stderr if args.json else sys.stdout)

    with Storage(settings.duckdb_path, read_only=True) as storage:
        analysis = analyze_asset(
            storage,
            universe,
            args.asset,
            horizon_days=args.horizon,
            decision_time_utc=args.decision_time,
            risk=_risk_config_from_args(args),
            min_train_rows=args.min_train_rows,
            gbm_iterations=args.gbm_iterations,
            gbm_learning_rate=args.gbm_learning_rate,
            gbm_leaves=args.gbm_leaves,
            extra_warnings=extra_warnings,
        )
    if args.json:
        print(json.dumps(analysis_payload(analysis), sort_keys=True))
    else:
        _print_analysis(analysis)
        if analysis.status == "not_found" and not args.add:
            print(f"\nhint: run `quant-desk analyze {args.asset} --add` to onboard it")
    return 1 if analysis.status == "not_found" else 0


def _print_paper_recommendations(recommendations: Sequence[PaperRecommendation]) -> None:
    print(
        f"{'DECISION':16} {'SYMBOL':10} {'SIDE':5} {'RES':4} {'STATUS':9} "
        f"{'ENTRY':>10} {'EXIT':>10} {'REASON':8} {'GROSS':>9} {'NET':>9} {'R':>7}"
    )
    for recommendation in recommendations:
        exit_price = (
            f"{recommendation.exit_price:10.2f}" if recommendation.exit_price is not None else ""
        )
        reason = recommendation.exit_reason or "open"
        gross = (
            f"{recommendation.gross_return:9.4f}" if recommendation.gross_return is not None else ""
        )
        realized = (
            f"{recommendation.realized_return:9.4f}"
            if recommendation.realized_return is not None
            else ""
        )
        r_multiple = (
            f"{recommendation.r_multiple:7.3f}" if recommendation.r_multiple is not None else ""
        )
        print(
            f"{recommendation.decision_ts:%Y-%m-%d %H:%M} "
            f"{recommendation.symbol:10} {recommendation.side:5} "
            f"{recommendation.resolution:4} {recommendation.decision_status:9} "
            f"{recommendation.entry:10.2f} {exit_price} {reason:8} "
            f"{gross} {realized} {r_multiple}"
        )


def _cmd_paper_list(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path, read_only=True) as storage:
        recommendations = storage.read_paper_recommendations(open_only=args.open)
    status = getattr(args, "status", None)
    if status:
        recommendations = [item for item in recommendations if item.decision_status == status]
    if not recommendations:
        print("paper journal is empty")
        return 0
    _print_paper_recommendations(recommendations)
    stats = summarize_paper(recommendations)
    print(
        f"closed {stats.closed} | win rate {stats.win_rate:.1%} | "
        f"avg gross {stats.average_gross_return:.2%} | "
        f"avg net {stats.average_return:.2%} | total R {stats.total_r:.2f} | "
        f"targets {stats.targets} | stops {stats.stops} | horizons {stats.horizons}"
    )
    return 0


def _cmd_paper_evaluate(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path) as storage:
        outcomes, skipped = evaluate_open_recommendations(storage)
        recommendations = storage.read_paper_recommendations()
    if outcomes:
        print(f"evaluated {len(outcomes)} paper recommendations")
        for outcome in outcomes:
            print(
                f"{outcome.recommendation.symbol:10} {outcome.recommendation.side:5} "
                f"{outcome.exit_reason:8} gross {outcome.gross_return:9.4f} "
                f"net {outcome.realized_return:9.4f} {outcome.r_multiple:7.3f}"
            )
    else:
        print("no paper recommendations ready to evaluate")
    if skipped:
        print(f"skipped {skipped} recommendations without enough candle data")
    stats = summarize_paper(recommendations)
    print(
        f"closed {stats.closed} | win rate {stats.win_rate:.1%} | "
        f"avg gross {stats.average_gross_return:.2%} | "
        f"avg net {stats.average_return:.2%} | total R {stats.total_r:.2f}"
    )
    return 0


def _latest_paper_for_symbol(
    storage: Storage,
    symbol: str,
    resolution: str | None,
) -> PaperRecommendation | None:
    candidates = [
        item
        for item in storage.read_paper_recommendations()
        if item.symbol == symbol.upper() and (resolution is None or item.resolution == resolution)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item.decision_ts, item.resolution))


def _cmd_paper_take(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path) as storage:
        recommendation = _latest_paper_for_symbol(
            storage,
            args.symbol,
            args.resolution,
        )
        if recommendation is None:
            print(f"no paper recommendation found for {args.symbol.upper()}")
            return 1
        storage.set_paper_decision(
            recommendation.decision_ts,
            recommendation.symbol,
            recommendation.resolution,
            taken=True,
            notes=args.notes,
        )
    print(
        f"marked TAKEN: {recommendation.symbol} {recommendation.side.upper()} "
        f"{recommendation.resolution} | entry {recommendation.entry:.2f} "
        f"stop {recommendation.stop:.2f} target {recommendation.target:.2f}"
    )
    if args.notes:
        print(f"notes: {args.notes}")
    print("paper journal only; no order was placed")
    return 0


def _cmd_paper_skip(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path) as storage:
        recommendation = _latest_paper_for_symbol(
            storage,
            args.symbol,
            args.resolution,
        )
        if recommendation is None:
            print(f"no paper recommendation found for {args.symbol.upper()}")
            return 1
        storage.set_paper_decision(
            recommendation.decision_ts,
            recommendation.symbol,
            recommendation.resolution,
            taken=False,
            skip_reason=args.reason,
        )
    print(
        f"marked SKIPPED: {recommendation.symbol} {recommendation.side.upper()} "
        f"{recommendation.resolution}"
    )
    if args.reason:
        print(f"reason: {args.reason}")
    print("paper journal only; no order was placed")
    return 0


def _cmd_paper_report(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path, read_only=True) as storage:
        recommendations = storage.read_paper_recommendations()
    if not recommendations:
        print("paper journal is empty")
        return 0
    counts = {
        "proposed": sum(1 for item in recommendations if item.taken is None),
        "taken": sum(1 for item in recommendations if item.taken is True),
        "skipped": sum(1 for item in recommendations if item.taken is False),
    }
    scope = args.scope
    if scope == "taken":
        recommendations = [item for item in recommendations if item.taken is True]
    elif scope == "skipped":
        recommendations = [item for item in recommendations if item.taken is False]
    elif scope == "proposed":
        recommendations = [item for item in recommendations if item.taken is None]
    print(
        f"journal: {counts['proposed']} proposed | {counts['taken']} taken | "
        f"{counts['skipped']} skipped"
    )
    if not recommendations:
        print(f"no {scope} paper recommendations")
        return 0
    report = build_paper_report(recommendations)
    stats = report.stats
    print(
        f"closed {stats.closed} | open {report.open_positions} | "
        f"win rate {stats.win_rate:.1%} | "
        f"avg gross {stats.average_gross_return:.2%} | "
        f"avg net {stats.average_return:.2%} | "
        f"total R {stats.total_r:.2f} | expectancy {report.expectancy_r:.3f}R | "
        f"max DD {report.max_drawdown_r:.2f}R"
    )
    if report.brier_score is not None:
        print(f"brier score {report.brier_score:.4f} (lower is better)")
    if report.by_symbol:
        print("\nby symbol:")
        print(f"{'SYMBOL':12} {'TRADES':>6} {'WIN':>6} {'AVG NET':>9} {'TOTAL R':>10}")
        for group in report.by_symbol:
            print(
                f"{group.key:12} {group.trades:6d} {group.win_rate:6.1%} "
                f"{group.average_return:9.2%} {group.total_r:10.2f}"
            )
    if report.by_resolution:
        print("\nby resolution:")
        print(f"{'RES':6} {'TRADES':>6} {'WIN':>6} {'AVG NET':>9} {'TOTAL R':>10}")
        for group in report.by_resolution:
            print(
                f"{group.key:6} {group.trades:6d} {group.win_rate:6.1%} "
                f"{group.average_return:9.2%} {group.total_r:10.2f}"
            )
    if report.calibration:
        print("\ncalibration (probability price rises):")
        print(f"{'BUCKET':10} {'COUNT':>6} {'PRED':>7} {'ACTUAL':>7}")
        for bucket in report.calibration:
            print(
                f"{bucket.lower:.1f}-{bucket.upper:.1f} {bucket.count:6d} "
                f"{bucket.predicted_up:7.1%} {bucket.actual_up:7.1%}"
            )
    return 0


def _format_age(value: datetime, *, now: datetime) -> str:
    age = now - value
    hours = age.total_seconds() / 3600
    if hours < 48:
        return f"{hours:.1f}h old"
    return f"{hours / 24:.1f}d old"


def _cmd_status(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    now = utc_now()
    with Storage(settings.duckdb_path, read_only=True) as storage:
        recommendations = storage.read_paper_recommendations()
        runs = storage.read_nightly_runs(limit=5)
        decisions = storage.read_decision_log()
        latest = storage.latest_candle_times(
            universe.symbol_names,
            universe.timeframes,
        )
        readiness = check_nightly_readiness(
            storage,
            universe,
            as_of=now,
            run_quality=False,
        )
    report = build_paper_report(recommendations)
    stats = report.stats
    print(f"quant desk status | {now.isoformat()}")
    print(f"database {settings.duckdb_path}")
    print(
        f"universe {len(universe.symbol_names)} symbols x "
        f"{', '.join(universe.timeframes)} | decision time configured by nightly"
    )
    print(
        f"paper closed {stats.closed} | open {report.open_positions} | "
        f"win rate {stats.win_rate:.1%} | net {stats.average_return:.2%} | "
        f"total R {stats.total_r:.2f}"
    )
    tradeable = sum(1 for entry in decisions if entry.tradeable)
    print(f"decision log {len(decisions)} decisions ({tradeable} tradeable)")
    print(
        f"data readiness {'OK' if readiness.ready else 'BLOCKED'} | "
        f"errors {len(readiness.errors)} | warnings {len(readiness.warnings)}"
    )
    for error in readiness.errors[:3]:
        print(f"  - {error}")
    print("latest candles:")
    for symbol in universe.symbol_names:
        parts: list[str] = []
        for resolution in universe.timeframes:
            value = latest.get((symbol, resolution))
            parts.append(
                f"{resolution} "
                + (value.strftime("%Y-%m-%d %H:%M") if value else "missing")
                + (f" ({_format_age(value, now=now)})" if value else "")
            )
        print(f"  {symbol:10} " + " | ".join(parts))
    if runs:
        print("recent nightly runs:")
        for run in runs:
            finished = run.finished_at.isoformat() if run.finished_at else "running"
            print(
                f"  {run.started_at:%Y-%m-%d %H:%M} {run.status:8} "
                f"signals {run.signals} saved {run.saved} finished {finished}"
            )
    else:
        print("no nightly runs recorded")
    return 0


def _cmd_paper(args: argparse.Namespace) -> int:
    if args.paper_command == "list":
        return _cmd_paper_list(args)
    if args.paper_command == "evaluate":
        return _cmd_paper_evaluate(args)
    if args.paper_command == "report":
        return _cmd_paper_report(args)
    if args.paper_command == "take":
        return _cmd_paper_take(args)
    if args.paper_command == "skip":
        return _cmd_paper_skip(args)
    raise ValueError(f"unknown paper command: {args.paper_command}")


def _print_nightly(result: NightlyResult) -> None:
    print(f"nightly {result.status} | run {result.run_id}")
    print(f"window {result.refresh_start.isoformat()} -> {result.refresh_end.isoformat()}")
    print(
        f"signals {result.signals} | recommendations {len(result.recommendations)} | "
        f"saved {result.saved}"
    )
    print(
        f"paper evaluated {result.paper_evaluated} | waiting {result.paper_skipped} | "
        f"closed {result.paper_stats.closed}"
    )
    if result.recommendations:
        _print_recommendations(list(result.recommendations))
    else:
        print("no recommendations: thresholds not met")
    if result.error:
        print(f"error: {result.error}")
    if result.warnings:
        print("warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")


def _cmd_brief(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    risk = _risk_config_from_args(args)
    with Storage(settings.duckdb_path, read_only=True) as storage:
        try:
            brief = build_market_brief(storage, universe, risk)
        except ValueError as exc:
            print(str(exc))
            return 1
    print(format_market_brief(brief))
    return 0 if brief.readiness.ready else 1


def _cmd_nightly(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    risk = _risk_config_from_args(args)
    try:
        with (
            nightly_lock(settings.data_dir / "nightly.lock"),
            DeltaClient(
                settings.delta_base_url,
                timeout_seconds=settings.delta_timeout_seconds,
                max_retries=settings.delta_max_retries,
                pause_seconds=settings.delta_request_pause_seconds,
                user_agent=settings.user_agent,
            ) as client,
            Storage(settings.duckdb_path) as storage,
        ):
            result = run_nightly(
                client,
                storage,
                universe,
                settings,
                refresh_days=args.refresh_days,
                horizon_days=args.horizon,
                decision_time_utc=args.decision_time,
                min_train_rows=args.min_train_rows,
                gbm_iterations=args.gbm_iterations,
                gbm_learning_rate=args.gbm_learning_rate,
                gbm_leaves=args.gbm_leaves,
                risk=risk,
                save=args.save,
                save_paper=args.save_paper,
                ingest_context=args.ingest_context,
                context_config_path=(
                    Path(args.context_config) if getattr(args, "context_config", None) else None
                ),
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
            )
    except NightlyLockError as exc:
        print(str(exc), file=sys.stderr)
        if args.notify:
            _send_telegram_text(
                settings,
                f"<b>Quant Desk nightly failed</b>\n{exc}",
            )
        return 1

    notify_status = 0
    if args.notify:
        notify_status = _send_telegram_text(
            settings,
            format_nightly_summary(result),
        )
    _print_nightly(result)
    if result.status in ("failed", "degraded", "blocked") or notify_status:
        return 1
    return 0


def _cmd_quality(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(Path(args.config))
    if args.symbols:
        symbols = args.symbols
    elif args.dataset == "candles" and args.venue == "yahoo":
        fallback_path = Path(
            getattr(args, "fallback_config", None) or settings.fallback_config_path
        )
        symbols = load_fallback_config(fallback_path).symbol_names
    else:
        symbols = universe.symbol_names
    resolutions = args.resolutions or universe.timeframes
    with Storage(settings.duckdb_path, read_only=not args.record) as storage:
        issues = []
        if args.dataset in ("candles", "all"):
            issues.extend(
                check_storage(
                    storage,
                    symbols=symbols,
                    resolutions=resolutions,
                    venue=args.venue,
                )
            )
        if args.dataset in ("derivatives", "all"):
            issues.extend(
                check_storage_derivatives(
                    storage,
                    symbols=symbols,
                    resolutions=resolutions,
                )
            )
        if args.dataset in ("features", "all"):
            issues.extend(
                check_storage_features(
                    storage,
                    symbols=symbols,
                    resolutions=resolutions,
                    expected_horizons=args.horizons,
                )
            )
        if args.record:
            storage.record_quality_issues(issues)

    errors = 0
    for issue in issues:
        if issue.severity == "error":
            errors += 1
        print(
            f"{issue.severity:7} {issue.symbol:10} {issue.resolution:4} "
            f"{issue.issue_type:24} {issue.details}"
        )
    print(f"issues: {len(issues)} (errors: {errors})")
    if args.strict and errors:
        return 1
    return 0


def _cmd_fallback(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    fallback_path = Path(getattr(args, "fallback_config", None) or settings.fallback_config_path)
    fallback_config = load_fallback_config(fallback_path)
    start_dt, end_dt = resolve_window(start=args.start, end=args.end, years=args.years)
    with (
        ContextClient(
            timeout_seconds=settings.context_timeout_seconds,
            max_retries=settings.context_max_retries,
            pause_seconds=settings.context_request_pause_seconds,
            user_agent=settings.user_agent,
        ) as client,
        Storage(settings.duckdb_path) as storage,
    ):
        ingestor = YahooIngestor(client, storage, fallback_config)
        results = ingestor.backfill(
            start=start_dt,
            end=end_dt,
            symbols=args.symbols,
            resolutions=args.resolutions,
        )
    print(f"window: {start_dt.isoformat()} -> {end_dt.isoformat()}")
    return 1 if _print_results(results) else 0


def _cmd_context(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    context_path = Path(getattr(args, "context_config", None) or settings.context_config_path)
    context_config = load_context_config(context_path)

    if args.context_command == "coverage":
        with Storage(settings.duckdb_path, read_only=True) as storage:
            series = storage.context_coverage()
            news = storage.news_coverage()
        if not series and not news:
            print("no context data")
            return 0
        if series:
            print(f"{'CATEGORY':10} {'SERIES':32} {'ROWS':>6}  {'FIRST':10}  {'LAST':10}")
            for row in series:
                first = row["first_date"].isoformat() if row["first_date"] else "-"
                last = row["last_date"].isoformat() if row["last_date"] else "-"
                print(
                    f"{row['category']:10} {row['series_id']:32} {row['rows']:6d}  "
                    f"{first:10}  {last:10}"
                )
        if news:
            print()
            print(f"{'SOURCE':16} {'ITEMS':>6}  {'FIRST':19}  {'LAST':19}")
            for row in news:
                first = (
                    row["first_published"].strftime("%Y-%m-%d %H:%M:%S")
                    if row["first_published"]
                    else "-"
                )
                last = (
                    row["last_published"].strftime("%Y-%m-%d %H:%M:%S")
                    if row["last_published"]
                    else "-"
                )
                print(f"{row['source']:16} {row['rows']:6d}  {first:19}  {last:19}")
        return 0

    with (
        ContextClient(
            timeout_seconds=settings.context_timeout_seconds,
            max_retries=settings.context_max_retries,
            pause_seconds=settings.context_request_pause_seconds,
            user_agent=settings.user_agent,
        ) as client,
        Storage(settings.duckdb_path) as storage,
    ):
        ingestor = ContextIngestor(client, storage, context_config)
        if args.context_command == "all":
            results = ingestor.ingest_all()
        elif args.context_command == "fred":
            results = ingestor.ingest_fred(args.series)
        elif args.context_command == "defillama":
            results = ingestor.ingest_defillama(args.protocols)
        elif args.context_command == "sentiment":
            results = ingestor.ingest_sentiment()
        elif args.context_command == "news":
            results = ingestor.ingest_rss(args.feeds)
        else:
            raise ValueError(f"unknown context command: {args.context_command}")
    return 1 if _print_results(results) else 0


def _add_common_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="path to universe YAML (default: configs/universe.yaml)",
    )
    parser.add_argument(
        "--context-config",
        default=argparse.SUPPRESS,
        help="path to context YAML (default: configs/context.yaml)",
    )
    parser.add_argument(
        "--fallback-config",
        default=argparse.SUPPRESS,
        help="path to fallback YAML (default: configs/fallback.yaml)",
    )
    parser.add_argument("--data-dir", default=argparse.SUPPRESS, help="override data directory")
    parser.add_argument("--log-level", default=argparse.SUPPRESS, help="override log level")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-desk",
        description="Research and recommendation engine for Delta India perpetual futures.",
    )
    parser.add_argument(
        "--config",
        default="configs/universe.yaml",
        help="path to universe YAML (default: configs/universe.yaml)",
    )
    parser.add_argument(
        "--context-config",
        help="path to context YAML (default: configs/context.yaml)",
    )
    parser.add_argument(
        "--fallback-config",
        help="path to fallback YAML (default: configs/fallback.yaml)",
    )
    parser.add_argument("--data-dir", help="override data directory")
    parser.add_argument("--log-level", help="override log level")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_db = subparsers.add_parser("init-db", help="create the DuckDB schema")
    _add_common_overrides(init_db)

    coverage = subparsers.add_parser(
        "coverage", help="show candle coverage by symbol and timeframe"
    )
    _add_common_overrides(coverage)

    export = subparsers.add_parser("export", help="export DuckDB tables to Parquet")
    _add_common_overrides(export)

    ingest = subparsers.add_parser("ingest", help="ingest a single dataset")
    _add_common_overrides(ingest)
    ingest_sub = ingest.add_subparsers(dest="dataset", required=True)

    products = ingest_sub.add_parser("instruments", help="refresh instrument metadata")
    _add_common_overrides(products)
    products.add_argument("--symbols", nargs="+", help="subset of universe symbols")

    tickers = ingest_sub.add_parser("tickers", help="snapshot funding, OI, and prices")
    _add_common_overrides(tickers)
    tickers.add_argument("--symbols", nargs="+", help="subset of universe symbols")

    candles = ingest_sub.add_parser("candles", help="fetch one symbol/timeframe")
    _add_common_overrides(candles)
    candles.add_argument("--symbols", nargs="+", required=True)
    candles.add_argument("--resolution", choices=sorted(SUPPORTED_RESOLUTIONS), required=True)
    candles.add_argument("--start", help="UTC ISO date/time, e.g. 2024-01-01")
    candles.add_argument("--end", help="UTC ISO date/time (default: now)")
    candles.add_argument(
        "--years", type=float, default=3.0, help="window size if --start is omitted"
    )

    backfill = subparsers.add_parser("backfill", help="backfill all configured symbols/timeframes")
    _add_common_overrides(backfill)
    backfill.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    backfill.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    backfill.add_argument("--start", help="UTC ISO date/time")
    backfill.add_argument("--end", help="UTC ISO date/time (default: now)")
    backfill.add_argument(
        "--years", type=float, default=3.0, help="window size if --start is omitted"
    )

    derivatives = subparsers.add_parser(
        "derivatives",
        help="backfill Delta funding-rate and open-interest history",
    )
    _add_common_overrides(derivatives)
    derivatives.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    derivatives.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    derivatives.add_argument(
        "--categories",
        nargs="+",
        choices=["funding", "open-interest"],
        help="subset of derivative metrics (default: both)",
    )
    derivatives.add_argument("--start", help="UTC ISO date/time")
    derivatives.add_argument("--end", help="UTC ISO date/time (default: now)")
    derivatives.add_argument(
        "--years",
        type=float,
        default=3.0,
        help="window size if --start is omitted",
    )

    features = subparsers.add_parser(
        "features",
        help="build point-in-time features and forward-return labels",
    )
    _add_common_overrides(features)
    features.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    features.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    features.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=list(DEFAULT_HORIZONS),
        help="forward-return horizons in days (default: 1 3 7)",
    )

    dataset = subparsers.add_parser(
        "dataset",
        help="assemble a wide feature/label training dataset",
    )
    _add_common_overrides(dataset)
    dataset.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    dataset.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    dataset.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        help="subset of label horizons (default: all available)",
    )
    dataset.add_argument(
        "--output",
        help="output Parquet path (default: <data-dir>/parquet/training_dataset.parquet)",
    )

    evaluate = subparsers.add_parser(
        "evaluate",
        help="run time-based walk-forward baseline evaluation",
    )
    _add_common_overrides(evaluate)
    evaluate.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    evaluate.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    evaluate.add_argument(
        "--horizon",
        type=int,
        default=7,
        help="forward-return horizon in days (default: 7)",
    )
    evaluate.add_argument(
        "--baselines",
        nargs="+",
        choices=BASELINES,
        default=list(BASELINES),
        help="baselines to evaluate (default: all)",
    )
    evaluate.add_argument(
        "--decision-time",
        type=_parse_decision_time,
        default="21:00",
        help="decision time in IST, HH:MM (default: 21:00); use 'all' for every bar",
    )
    evaluate.add_argument(
        "--ridge-alpha",
        type=float,
        default=DEFAULT_RIDGE_ALPHA,
        help=f"ridge regularization strength (default: {DEFAULT_RIDGE_ALPHA})",
    )
    evaluate.add_argument(
        "--gbm-iterations",
        type=int,
        default=DEFAULT_GBM_ITERATIONS,
        help=f"gradient-boosting iterations (default: {DEFAULT_GBM_ITERATIONS})",
    )
    evaluate.add_argument(
        "--gbm-learning-rate",
        type=float,
        default=DEFAULT_GBM_LEARNING_RATE,
        help=f"gradient-boosting learning rate (default: {DEFAULT_GBM_LEARNING_RATE})",
    )
    evaluate.add_argument(
        "--gbm-leaves",
        type=int,
        default=DEFAULT_GBM_LEAVES,
        help=f"gradient-boosting max leaves (default: {DEFAULT_GBM_LEAVES})",
    )
    evaluate.add_argument("--n-folds", type=int, default=3, help="walk-forward folds (default: 3)")
    evaluate.add_argument(
        "--test-days", type=int, default=30, help="test window days (default: 30)"
    )
    evaluate.add_argument(
        "--min-train-days",
        type=int,
        default=180,
        help="minimum expanding training history (default: 180)",
    )

    diagnostics = subparsers.add_parser(
        "diagnostics",
        help="rank features by cross-sectional and time-series IC",
    )
    _add_common_overrides(diagnostics)
    diagnostics.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    diagnostics.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    diagnostics.add_argument(
        "--horizon",
        type=int,
        default=7,
        help="forward-return horizon in days (default: 7)",
    )
    diagnostics.add_argument(
        "--decision-time",
        type=_parse_decision_time,
        default="21:00",
        help="decision time in IST, HH:MM (default: 21:00); use 'all' for every bar",
    )
    diagnostics.add_argument(
        "--min-obs",
        type=int,
        default=3,
        help="minimum observations per IC group (default: 3)",
    )
    diagnostics.add_argument(
        "--top",
        type=int,
        default=20,
        help="show top N features; 0 shows all (default: 20)",
    )

    signals = subparsers.add_parser(
        "signals",
        help="train on history and score the latest decision",
    )
    _add_common_overrides(signals)
    signals.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    signals.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    signals.add_argument(
        "--horizon",
        type=int,
        default=7,
        help="forward-return horizon in days (default: 7)",
    )
    signals.add_argument(
        "--decision-time",
        type=_parse_decision_time,
        default="21:00",
        help="decision time in IST, HH:MM (default: 21:00); use 'all' for every bar",
    )
    signals.add_argument(
        "--min-train-rows",
        type=int,
        default=200,
        help="minimum training rows per resolution (default: 200)",
    )
    signals.add_argument(
        "--gbm-iterations",
        type=int,
        default=DEFAULT_GBM_ITERATIONS,
        help=f"gradient-boosting iterations (default: {DEFAULT_GBM_ITERATIONS})",
    )
    signals.add_argument(
        "--gbm-learning-rate",
        type=float,
        default=DEFAULT_GBM_LEARNING_RATE,
        help=f"gradient-boosting learning rate (default: {DEFAULT_GBM_LEARNING_RATE})",
    )
    signals.add_argument(
        "--gbm-leaves",
        type=int,
        default=DEFAULT_GBM_LEAVES,
        help=f"gradient-boosting max leaves (default: {DEFAULT_GBM_LEAVES})",
    )

    recommend = subparsers.add_parser(
        "recommend",
        help="build risk-sized recommendations for the latest decision",
    )
    _add_common_overrides(recommend)
    recommend.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    recommend.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    recommend.add_argument("--horizon", type=int, default=7, help="forward-return horizon in days")
    recommend.add_argument(
        "--decision-time",
        type=_parse_decision_time,
        default="21:00",
        help="decision time in IST, HH:MM (default: 21:00)",
    )
    recommend.add_argument("--min-train-rows", type=int, default=200)
    recommend.add_argument("--gbm-iterations", type=int, default=DEFAULT_GBM_ITERATIONS)
    recommend.add_argument("--gbm-learning-rate", type=float, default=DEFAULT_GBM_LEARNING_RATE)
    recommend.add_argument("--gbm-leaves", type=int, default=DEFAULT_GBM_LEAVES)
    recommend.add_argument("--capital", type=float, default=100000.0)
    recommend.add_argument(
        "--deployment",
        type=float,
        default=0.05,
        help="maximum gross notional as a fraction of capital (default: 0.05)",
    )
    recommend.add_argument("--max-positions", type=int, default=3)
    recommend.add_argument("--max-asset-fraction", type=float, default=0.15)
    recommend.add_argument("--max-total-loss", type=float, default=0.02)
    recommend.add_argument("--min-expected-return", type=float, default=0.005)
    recommend.add_argument("--min-probability", type=float, default=0.55)
    recommend.add_argument("--atr-stop-multiple", type=float, default=2.0)
    recommend.add_argument("--min-stop-pct", type=float, default=0.01)
    recommend.add_argument("--max-stop-pct", type=float, default=0.15)
    recommend.add_argument(
        "--notify",
        action="store_true",
        help="send the recommendation summary to Telegram",
    )
    recommend.add_argument(
        "--save",
        action="store_true",
        help="save the recommendations to the paper-trading journal",
    )
    recommend.add_argument(
        "--fee-bps",
        type=float,
        default=DEFAULT_PAPER_FEE_BPS,
        help=f"taker fee per side in basis points (default: {DEFAULT_PAPER_FEE_BPS:g})",
    )
    recommend.add_argument(
        "--slippage-bps",
        type=float,
        default=DEFAULT_PAPER_SLIPPAGE_BPS,
        help=(f"slippage per side in basis points (default: {DEFAULT_PAPER_SLIPPAGE_BPS:g})"),
    )
    recommend.add_argument(
        "--json",
        action="store_true",
        help="print a machine-readable JSON payload",
    )

    brief = subparsers.add_parser(
        "brief",
        help="show the latest actionable market brief for manual paper decisions",
    )
    _add_common_overrides(brief)
    brief.add_argument("--capital", type=float, default=100000.0)
    brief.add_argument("--deployment", type=float, default=0.05)
    brief.add_argument("--max-positions", type=int, default=3)
    brief.add_argument("--max-asset-fraction", type=float, default=0.15)
    brief.add_argument("--max-total-loss", type=float, default=0.02)
    brief.add_argument("--min-expected-return", type=float, default=0.005)
    brief.add_argument("--min-probability", type=float, default=0.55)
    brief.add_argument("--atr-stop-multiple", type=float, default=2.0)
    brief.add_argument("--min-stop-pct", type=float, default=0.01)
    brief.add_argument("--max-stop-pct", type=float, default=0.15)

    nightly = subparsers.add_parser(
        "nightly",
        help="refresh data, update context, rebuild features, evaluate paper, and save recommendations",
    )
    _add_common_overrides(nightly)
    nightly.add_argument(
        "--refresh-days",
        type=int,
        default=30,
        help="recent days to refresh (default: 30)",
    )
    nightly.add_argument("--horizon", type=int, default=7, help="forward-return horizon in days")
    nightly.add_argument(
        "--decision-time",
        type=_parse_decision_time,
        default="21:00",
        help="decision time in IST, HH:MM (default: 21:00)",
    )
    nightly.add_argument("--min-train-rows", type=int, default=200)
    nightly.add_argument("--gbm-iterations", type=int, default=DEFAULT_GBM_ITERATIONS)
    nightly.add_argument("--gbm-learning-rate", type=float, default=DEFAULT_GBM_LEARNING_RATE)
    nightly.add_argument("--gbm-leaves", type=int, default=DEFAULT_GBM_LEAVES)
    nightly.add_argument("--capital", type=float, default=100000.0)
    nightly.add_argument("--deployment", type=float, default=0.05)
    nightly.add_argument("--max-positions", type=int, default=3)
    nightly.add_argument("--max-asset-fraction", type=float, default=0.15)
    nightly.add_argument("--max-total-loss", type=float, default=0.02)
    nightly.add_argument("--min-expected-return", type=float, default=0.005)
    nightly.add_argument("--min-probability", type=float, default=0.55)
    nightly.add_argument("--atr-stop-multiple", type=float, default=2.0)
    nightly.add_argument("--min-stop-pct", type=float, default=0.01)
    nightly.add_argument("--max-stop-pct", type=float, default=0.15)
    nightly.add_argument(
        "--fee-bps",
        type=float,
        default=DEFAULT_PAPER_FEE_BPS,
        help=f"taker fee per side in basis points (default: {DEFAULT_PAPER_FEE_BPS:g})",
    )
    nightly.add_argument(
        "--slippage-bps",
        type=float,
        default=DEFAULT_PAPER_SLIPPAGE_BPS,
        help=(f"slippage per side in basis points (default: {DEFAULT_PAPER_SLIPPAGE_BPS:g})"),
    )
    nightly.add_argument(
        "--no-save",
        action="store_false",
        dest="save",
        help="do not write the decision log or paper recommendations",
    )
    nightly.add_argument(
        "--no-paper",
        action="store_false",
        dest="save_paper",
        help="write the decision log but skip the paper journal",
    )
    nightly.add_argument(
        "--no-context",
        action="store_false",
        dest="ingest_context",
        help="skip external context ingestion",
    )
    nightly.add_argument(
        "--notify",
        action="store_true",
        help="send the nightly summary to Telegram",
    )
    nightly.set_defaults(save=True, save_paper=True, ingest_context=True)

    analyze = subparsers.add_parser(
        "analyze",
        help="analyze one asset using technical, derivatives, and macro signals",
    )
    _add_common_overrides(analyze)
    analyze.add_argument("asset", help="asset or symbol, e.g. BTC, BTCUSD, ETH")
    analyze.add_argument(
        "--add",
        action="store_true",
        help="onboard a missing Delta perpetual into the research watchlist",
    )
    analyze.add_argument(
        "--years",
        type=float,
        default=3.0,
        help="history window for --add ingestion (default: 3)",
    )
    analyze.add_argument(
        "--refresh",
        action="store_true",
        help="refresh recent candles, funding, OI, and features before analysis",
    )
    analyze.add_argument(
        "--refresh-days",
        type=int,
        default=30,
        help="recent days to fetch with --refresh (default: 30)",
    )
    analyze.add_argument("--horizon", type=int, default=7, help="forward-return horizon in days")
    analyze.add_argument(
        "--decision-time",
        type=_parse_decision_time,
        default="21:00",
        help="decision time in IST, HH:MM (default: 21:00)",
    )
    analyze.add_argument("--min-train-rows", type=int, default=200)
    analyze.add_argument("--gbm-iterations", type=int, default=DEFAULT_GBM_ITERATIONS)
    analyze.add_argument("--gbm-learning-rate", type=float, default=DEFAULT_GBM_LEARNING_RATE)
    analyze.add_argument("--gbm-leaves", type=int, default=DEFAULT_GBM_LEAVES)
    analyze.add_argument("--capital", type=float, default=100000.0)
    analyze.add_argument(
        "--deployment",
        type=float,
        default=0.05,
        help="maximum gross notional as a fraction of capital (default: 0.05)",
    )
    analyze.add_argument("--max-positions", type=int, default=3)
    analyze.add_argument("--max-asset-fraction", type=float, default=0.15)
    analyze.add_argument("--max-total-loss", type=float, default=0.02)
    analyze.add_argument("--min-expected-return", type=float, default=0.005)
    analyze.add_argument("--min-probability", type=float, default=0.55)
    analyze.add_argument("--atr-stop-multiple", type=float, default=2.0)
    analyze.add_argument("--min-stop-pct", type=float, default=0.01)
    analyze.add_argument("--max-stop-pct", type=float, default=0.15)
    analyze.add_argument(
        "--json",
        action="store_true",
        help="print a machine-readable JSON payload",
    )

    paper = subparsers.add_parser("paper", help="inspect and evaluate the paper-trading journal")
    _add_common_overrides(paper)
    paper_sub = paper.add_subparsers(dest="paper_command", required=True)
    paper_list = paper_sub.add_parser("list", help="list logged paper recommendations")
    paper_list.add_argument("--open", action="store_true", help="show open recommendations only")
    paper_list.add_argument(
        "--status",
        choices=["proposed", "taken", "skipped"],
        help="show only one journal status",
    )
    paper_sub.add_parser("evaluate", help="evaluate open recommendations against candles")
    paper_report = paper_sub.add_parser("report", help="show paper performance and calibration")
    paper_report.add_argument(
        "--scope",
        choices=["all", "proposed", "taken", "skipped"],
        default="all",
        help="performance scope (default: all recommendations)",
    )
    paper_take = paper_sub.add_parser(
        "take", help="mark the latest recommendation for a symbol as taken"
    )
    paper_take.add_argument("symbol")
    paper_take.add_argument("--resolution", choices=sorted(SUPPORTED_RESOLUTIONS))
    paper_take.add_argument("--notes")
    paper_skip = paper_sub.add_parser(
        "skip", help="mark the latest recommendation for a symbol as skipped"
    )
    paper_skip.add_argument("symbol")
    paper_skip.add_argument("--resolution", choices=sorted(SUPPORTED_RESOLUTIONS))
    paper_skip.add_argument("--reason")

    status = subparsers.add_parser("status", help="show data, nightly, and paper status")
    _add_common_overrides(status)

    quality = subparsers.add_parser("quality", help="run candle data-quality checks")
    _add_common_overrides(quality)
    quality.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    quality.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    quality.add_argument(
        "--dataset",
        choices=["candles", "derivatives", "features", "all"],
        default="candles",
        help=(
            "dataset to check (default: candles; derivatives = funding + OI; "
            "features = feature values + labels)"
        ),
    )
    quality.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=list(DEFAULT_HORIZONS),
        help="expected label horizons in days (default: 1 3 7)",
    )
    quality.add_argument(
        "--venue",
        default="delta_india",
        help="candle venue (default: delta_india; use yahoo for fallback data)",
    )
    quality.add_argument("--record", action="store_true", help="store issues in DuckDB")
    quality.add_argument("--strict", action="store_true", help="exit 1 when errors are found")

    fallback = subparsers.add_parser(
        "fallback",
        help="backfill short histories from Yahoo Finance",
    )
    _add_common_overrides(fallback)
    fallback.add_argument("--symbols", nargs="+", help="subset of fallback symbols")
    fallback.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    fallback.add_argument("--start", help="UTC ISO date/time")
    fallback.add_argument("--end", help="UTC ISO date/time (default: now)")
    fallback.add_argument(
        "--years", type=float, default=2.0, help="window size if --start is omitted"
    )

    context = subparsers.add_parser(
        "context",
        help="ingest free macro, DeFi, sentiment, and news data",
    )
    _add_common_overrides(context)
    context_sub = context.add_subparsers(dest="context_command", required=True)

    context_all = context_sub.add_parser("all", help="ingest every configured context source")
    _add_common_overrides(context_all)

    context_fred = context_sub.add_parser("fred", help="ingest FRED macro series")
    _add_common_overrides(context_fred)
    context_fred.add_argument("--series", nargs="+", help="subset of FRED series IDs")

    context_defi = context_sub.add_parser("defillama", help="ingest protocol TVL and fees")
    _add_common_overrides(context_defi)
    context_defi.add_argument("--protocols", nargs="+", help="subset of protocol slugs")

    context_sentiment = context_sub.add_parser(
        "sentiment",
        help="ingest the Fear & Greed index",
    )
    _add_common_overrides(context_sentiment)

    context_news = context_sub.add_parser("news", help="ingest RSS news headlines")
    _add_common_overrides(context_news)
    context_news.add_argument("--feeds", nargs="+", help="subset of RSS feed names")

    context_coverage = context_sub.add_parser(
        "coverage",
        help="show context-series and news coverage",
    )
    _add_common_overrides(context_coverage)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = _settings_from_args(args)
    configure_logging(settings.log_level)

    if args.command == "init-db":
        return _cmd_init_db(args)
    if args.command == "coverage":
        return _cmd_coverage(args)
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "ingest":
        return _cmd_ingest(args)
    if args.command == "backfill":
        return _cmd_backfill(args)
    if args.command == "derivatives":
        return _cmd_derivatives(args)
    if args.command == "features":
        return _cmd_features(args)
    if args.command == "dataset":
        return _cmd_dataset(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    if args.command == "diagnostics":
        return _cmd_diagnostics(args)
    if args.command == "signals":
        return _cmd_signals(args)
    if args.command == "recommend":
        return _cmd_recommend(args)
    if args.command == "nightly":
        return _cmd_nightly(args)
    if args.command == "brief":
        return _cmd_brief(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "paper":
        return _cmd_paper(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "quality":
        return _cmd_quality(args)
    if args.command == "fallback":
        return _cmd_fallback(args)
    if args.command == "context":
        return _cmd_context(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
