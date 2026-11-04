from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from quant_desk.config import UniverseConfig
from quant_desk.features import DEFAULT_HORIZONS
from quant_desk.models import QualityIssue
from quant_desk.quality import (
    check_storage,
    check_storage_derivatives,
    check_storage_features,
)
from quant_desk.storage import Storage

MAX_CANDLE_AGE: dict[str, timedelta] = {
    "1h": timedelta(hours=6),
    "4h": timedelta(hours=12),
    "1d": timedelta(hours=48),
}
MAX_REPORTED_ISSUES = 20


@dataclass(frozen=True, slots=True)
class ReadinessCheck:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return not self.errors


def _format_issue(issue: QualityIssue) -> str:
    return (
        f"{issue.severity} {issue.symbol or '-'} {issue.resolution or '-'} "
        f"{issue.issue_type}: {issue.details}"
    )


def _split_issues(issues: list[QualityIssue]) -> tuple[list[str], list[str]]:
    errors = [_format_issue(issue) for issue in issues if issue.severity == "error"]
    warnings = [_format_issue(issue) for issue in issues if issue.severity != "error"]
    return errors, warnings


def check_nightly_readiness(
    storage: Storage,
    universe: UniverseConfig,
    *,
    as_of: datetime,
    run_quality: bool = True,
) -> ReadinessCheck:
    errors: list[str] = []
    warnings: list[str] = []
    latest_times = storage.latest_candle_times(
        universe.symbol_names,
        universe.timeframes,
    )
    for symbol in universe.symbol_names:
        for resolution in universe.timeframes:
            latest = latest_times.get((symbol, resolution))
            if latest is None:
                errors.append(f"missing candles for {symbol} {resolution}")
                continue
            age = as_of - latest
            max_age = MAX_CANDLE_AGE.get(resolution)
            if max_age is not None and age > max_age:
                errors.append(
                    f"stale candles for {symbol} {resolution}: "
                    f"latest {latest.isoformat()} is {age.total_seconds() / 3600:.1f}h old"
                )
            if age < timedelta(0):
                errors.append(
                    f"future candle timestamp for {symbol} {resolution}: "
                    f"{latest.isoformat()}"
                )

    if run_quality:
        try:
            issues = [
                *check_storage(
                    storage,
                    symbols=universe.symbol_names,
                    resolutions=universe.timeframes,
                ),
                *check_storage_derivatives(
                    storage,
                    symbols=universe.symbol_names,
                    resolutions=universe.timeframes,
                ),
                *check_storage_features(
                    storage,
                    symbols=universe.symbol_names,
                    resolutions=universe.timeframes,
                    expected_horizons=DEFAULT_HORIZONS,
                ),
            ]
        except Exception as exc:
            errors.append(f"quality checks failed: {exc}")
        else:
            quality_errors, quality_warnings = _split_issues(issues)
            errors.extend(quality_errors)
            warnings.extend(quality_warnings)

    def _cap(values: list[str]) -> tuple[str, ...]:
        if len(values) <= MAX_REPORTED_ISSUES:
            return tuple(values)
        hidden = len(values) - MAX_REPORTED_ISSUES
        return (*values[:MAX_REPORTED_ISSUES], f"... {hidden} more")

    return ReadinessCheck(errors=_cap(errors), warnings=_cap(warnings))
