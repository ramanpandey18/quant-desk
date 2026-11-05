from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from pathlib import Path

from quant_desk.config import Settings, UniverseConfig
from quant_desk.context.client import ContextClient
from quant_desk.context.config import load_context_config
from quant_desk.context.ingest import ContextIngestor
from quant_desk.features import DEFAULT_HORIZONS, FeatureBuilder, FeatureBuildResult
from quant_desk.ingestion.delta import DeltaIngestor
from quant_desk.models import DecisionLogEntry, IngestResult, utc_now
from quant_desk.paper import (
    PaperStats,
    evaluate_open_recommendations,
    summarize_paper,
)
from quant_desk.portfolio import (
    AggregateSignal,
    Recommendation,
    RiskConfig,
    aggregate_signals,
    build_recommendations,
)
from quant_desk.readiness import check_nightly_readiness
from quant_desk.signals import build_signals
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)


class NightlyLockError(RuntimeError):
    pass


@contextmanager
def nightly_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    try:
        try:
            flock(handle.fileno(), LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise NightlyLockError(f"nightly is already running: {path}") from exc
        try:
            yield
        finally:
            flock(handle.fileno(), LOCK_UN)
    finally:
        handle.close()


@dataclass(frozen=True, slots=True)
class NightlyResult:
    run_id: str
    status: str
    started_at: datetime
    finished_at: datetime
    refresh_start: datetime
    refresh_end: datetime
    ingest_results: tuple[IngestResult, ...]
    context_results: tuple[IngestResult, ...]
    feature_results: tuple[FeatureBuildResult, ...]
    recommendations: tuple[Recommendation, ...]
    paper_stats: PaperStats
    signals: int
    saved: int
    paper_evaluated: int
    paper_skipped: int
    warnings: tuple[str, ...]
    error: str | None = None


def _ingest_warnings(results: list[IngestResult], *, prefix: str) -> list[str]:
    return [
        f"{prefix} {result.dataset} {result.symbol or '-'} "
        f"{result.resolution or '-'} failed: {result.error}"
        for result in results
        if result.status != "success"
    ]


def _feature_warnings(results: list[FeatureBuildResult]) -> list[str]:
    return [
        f"features {result.symbol} {result.resolution} {result.status}: {result.error}"
        for result in results
        if result.status != "success"
    ]


def _no_trade_reason(signal: AggregateSignal, risk: RiskConfig) -> str:
    if (
        signal.expected_return >= risk.min_expected_return
        and signal.probability_up >= risk.min_probability
    ):
        return "eligible long not selected or risk-capped"
    if (
        signal.expected_return <= -risk.min_expected_return
        and signal.probability_up <= 1 - risk.min_probability
    ):
        return "eligible short not selected or risk-capped"
    return "threshold not met"


def _decision_entries(
    aggregates: list[AggregateSignal],
    recommendations: list[Recommendation],
    *,
    risk: RiskConfig,
) -> list[DecisionLogEntry]:
    selected = {recommendation.symbol: recommendation for recommendation in recommendations}
    recorded_at = utc_now()
    entries: list[DecisionLogEntry] = []
    for signal in aggregates:
        recommendation = selected.get(signal.symbol)
        entries.append(
            DecisionLogEntry(
                decision_ts=signal.decision_ts,
                symbol=signal.symbol,
                expected_return=signal.expected_return,
                probability_up=signal.probability_up,
                atr_pct=signal.atr_pct,
                resolutions=signal.resolutions,
                tradeable=recommendation is not None,
                side=recommendation.side if recommendation else None,
                resolution=recommendation.resolution if recommendation else None,
                reason=("selected" if recommendation else _no_trade_reason(signal, risk)),
                recorded_at=recorded_at,
            )
        )
    return entries


def run_nightly(
    client: object,
    storage: Storage,
    universe: UniverseConfig,
    settings: Settings,
    *,
    refresh_days: int = 30,
    horizon_days: int = 7,
    decision_time_utc: time,
    min_train_rows: int = 200,
    gbm_iterations: int,
    gbm_learning_rate: float,
    gbm_leaves: int,
    risk: RiskConfig,
    save: bool = True,
    save_paper: bool = True,
    ingest_context: bool = True,
    context_config_path: Path | None = None,
    fee_bps: float,
    slippage_bps: float,
    as_of: datetime | None = None,
) -> NightlyResult:
    if refresh_days <= 0:
        raise ValueError("refresh days must be positive")
    started_at = utc_now()
    refresh_end = as_of or started_at
    refresh_start = refresh_end - timedelta(days=refresh_days)
    run_id = uuid.uuid4().hex
    storage.start_nightly_run(
        run_id,
        started_at=started_at,
        refresh_start=refresh_start,
        refresh_end=refresh_end,
    )

    ingest_results: list[IngestResult] = []
    context_results: list[IngestResult] = []
    feature_results: list[FeatureBuildResult] = []
    recommendations: list[Recommendation] = []
    warnings: list[str] = []
    signal_count = 0
    saved = 0
    paper_evaluated = 0
    paper_skipped = 0
    paper_stats = summarize_paper([])

    try:
        ingestor = DeltaIngestor(client, storage, universe, settings)
        ingest_results.extend(
            ingestor.backfill(
                start=refresh_start,
                end=refresh_end,
                symbols=universe.symbol_names,
                resolutions=universe.timeframes,
            )
        )
        ingest_results.extend(
            ingestor.backfill_derivatives(
                start=refresh_start,
                end=refresh_end,
                symbols=universe.symbol_names,
                resolutions=universe.timeframes,
            )
        )
        critical_warnings = _ingest_warnings(ingest_results, prefix="ingest")
        warnings.extend(critical_warnings)

        if ingest_context:
            context_path = context_config_path or settings.context_config_path
            context_config = load_context_config(context_path)
            with ContextClient(
                timeout_seconds=settings.context_timeout_seconds,
                max_retries=settings.context_max_retries,
                pause_seconds=settings.context_request_pause_seconds,
                user_agent=settings.user_agent,
            ) as context_client:
                context_results.extend(
                    ContextIngestor(
                        context_client,
                        storage,
                        context_config,
                    ).ingest_all()
                )
            warnings.extend(_ingest_warnings(context_results, prefix="context"))

        feature_results.extend(
            FeatureBuilder(storage, horizons=DEFAULT_HORIZONS).build(
                symbols=universe.symbol_names,
                resolutions=universe.timeframes,
            )
        )
        feature_warnings = _feature_warnings(feature_results)
        critical_warnings.extend(feature_warnings)
        warnings.extend(feature_warnings)

        outcomes, paper_skipped = evaluate_open_recommendations(storage)
        paper_evaluated = len(outcomes)

        readiness = check_nightly_readiness(
            storage,
            universe,
            as_of=refresh_end,
        )
        warnings.extend(f"readiness: {warning}" for warning in readiness.warnings)
        warnings.extend(f"readiness: {error}" for error in readiness.errors)
        critical_warnings.extend(readiness.errors)

        if readiness.ready:
            columns, rows = storage.read_training_dataset(
                symbols=universe.symbol_names,
                resolutions=universe.timeframes,
                horizons=[horizon_days],
            )
            closes = storage.latest_closes(universe.symbol_names, universe.timeframes)
            signal_time = decision_time_utc
            signal_as_of = refresh_end
            if decision_time_utc is not None:
                scheduled = datetime.combine(refresh_end.date(), decision_time_utc, tzinfo=UTC)
                if scheduled <= refresh_end:
                    signal_as_of = scheduled
                else:
                    signal_time = time(refresh_end.hour, refresh_end.minute, refresh_end.second)
            signals = build_signals(
                columns,
                rows,
                horizon_days=horizon_days,
                decision_time_utc=signal_time,
                min_train_rows=min_train_rows,
                gbm_iterations=gbm_iterations,
                gbm_learning_rate=gbm_learning_rate,
                gbm_leaves=gbm_leaves,
                as_of=signal_as_of,
            )
            signal_count = len(signals)
            if not signals:
                warnings.append("no signals produced")
            aggregates = aggregate_signals(signals)
            recommendations = build_recommendations(
                aggregates,
                closes,
                risk,
            )
            if save:
                storage.save_decision_log(_decision_entries(aggregates, recommendations, risk=risk))
            if save and save_paper and recommendations:
                saved = storage.save_paper_recommendations(
                    recommendations,
                    horizon_days=horizon_days,
                    fee_bps=fee_bps,
                    slippage_bps=slippage_bps,
                )
        paper_stats = summarize_paper(storage.read_paper_recommendations())

        finished_at = utc_now()
        if readiness.errors:
            status = "blocked"
        elif critical_warnings:
            status = "degraded"
        else:
            status = "ok"
        storage.finish_nightly_run(
            run_id,
            finished_at=finished_at,
            status=status,
            signals=signal_count,
            recommendations=len(recommendations),
            saved=saved,
            paper_evaluated=paper_evaluated,
            paper_skipped=paper_skipped,
            warnings=warnings,
        )
        return NightlyResult(
            run_id=run_id,
            status=status,
            started_at=started_at,
            finished_at=finished_at,
            refresh_start=refresh_start,
            refresh_end=refresh_end,
            ingest_results=tuple(ingest_results),
            context_results=tuple(context_results),
            feature_results=tuple(feature_results),
            recommendations=tuple(recommendations),
            paper_stats=paper_stats,
            signals=signal_count,
            saved=saved,
            paper_evaluated=paper_evaluated,
            paper_skipped=paper_skipped,
            warnings=tuple(warnings),
        )
    except Exception as exc:
        logger.exception("nightly run failed")
        finished_at = utc_now()
        storage.finish_nightly_run(
            run_id,
            finished_at=finished_at,
            status="failed",
            signals=signal_count,
            recommendations=len(recommendations),
            saved=saved,
            paper_evaluated=paper_evaluated,
            paper_skipped=paper_skipped,
            warnings=warnings,
            error=str(exc),
        )
        return NightlyResult(
            run_id=run_id,
            status="failed",
            started_at=started_at,
            finished_at=finished_at,
            refresh_start=refresh_start,
            refresh_end=refresh_end,
            ingest_results=tuple(ingest_results),
            context_results=tuple(context_results),
            feature_results=tuple(feature_results),
            recommendations=tuple(recommendations),
            paper_stats=paper_stats,
            signals=signal_count,
            saved=saved,
            paper_evaluated=paper_evaluated,
            paper_skipped=paper_skipped,
            warnings=tuple(warnings),
            error=str(exc),
        )
