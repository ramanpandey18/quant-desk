from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import time

from quant_desk.modeling import (
    _as_float,
    _as_utc,
    _column_index,
    _correlation,
    _ranks,
    select_decision_rows,
)


@dataclass(frozen=True, slots=True)
class FeatureDiagnostic:
    feature: str
    horizon_days: int
    samples: int
    coverage: float
    cross_sectional_ic: float | None
    cross_sectional_std: float | None
    cross_sectional_sign: float | None
    time_series_ic: float | None
    time_series_std: float | None
    time_series_sign: float | None


def _summary(values: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    sign = (
        sum(1 for value in values if (value > 0) == (mean > 0)) / len(values)
        if mean != 0.0
        else 0.5
    )
    return mean, std, sign


def _grouped_ic(
    groups: dict[tuple[object, object], list[Sequence[object]]],
    *,
    feature_index: int,
    label_index: int,
    min_obs: int,
) -> list[float]:
    values: list[float] = []
    for rows in groups.values():
        pairs = [
            (feature, label)
            for row in rows
            if (feature := _as_float(row[feature_index])) is not None
            and (label := _as_float(row[label_index])) is not None
        ]
        if len(pairs) < min_obs:
            continue
        ic = _correlation(
            _ranks([feature for feature, _ in pairs]),
            _ranks([label for _, label in pairs]),
        )
        if ic is not None:
            values.append(ic)
    return values


def feature_diagnostics(
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    horizon_days: int,
    decision_time_utc: time | None = None,
    min_obs: int = 3,
) -> list[FeatureDiagnostic]:
    if min_obs < 2:
        raise ValueError("min_obs must be at least 2")

    label_index = _column_index(columns, f"label_ret_{horizon_days}d")
    symbol_index = _column_index(columns, "symbol")
    resolution_index = _column_index(columns, "resolution")
    ts_index = _column_index(columns, "ts")
    rows = [
        tuple(
            _as_utc(value) if index == ts_index else value
            for index, value in enumerate(row)
        )
        for row in rows
    ]

    if decision_time_utc is None:
        timed_rows = [(row[ts_index], row) for row in rows]
    else:
        selected_rows, decision_times = select_decision_rows(
            rows,
            ts_index=ts_index,
            symbol_index=symbol_index,
            resolution_index=resolution_index,
            decision_time_utc=decision_time_utc,
        )
        timed_rows = list(zip(decision_times, selected_rows, strict=True))

    cross_sections: dict[tuple[object, object], list[Sequence[object]]] = defaultdict(list)
    time_series: dict[tuple[object, object], list[Sequence[object]]] = defaultdict(list)
    labelled_rows = 0
    for timestamp, row in timed_rows:
        if _as_float(row[label_index]) is None:
            continue
        labelled_rows += 1
        symbol = row[symbol_index]
        resolution = row[resolution_index]
        cross_sections[(timestamp, resolution)].append(row)
        time_series[(symbol, resolution)].append(row)

    excluded_columns = {"venue", "symbol", "resolution", "ts"}
    diagnostics: list[FeatureDiagnostic] = []
    for feature_index, feature in enumerate(columns):
        if feature in excluded_columns or feature.startswith("label_"):
            continue
        samples = sum(
            1
            for _, row in timed_rows
            if _as_float(row[label_index]) is not None
            and _as_float(row[feature_index]) is not None
        )
        coverage = samples / labelled_rows if labelled_rows else 0.0
        cross_ic = _summary(
            _grouped_ic(
                cross_sections,
                feature_index=feature_index,
                label_index=label_index,
                min_obs=min_obs,
            )
        )
        series_ic = _summary(
            _grouped_ic(
                time_series,
                feature_index=feature_index,
                label_index=label_index,
                min_obs=min_obs,
            )
        )
        diagnostics.append(
            FeatureDiagnostic(
                feature=feature,
                horizon_days=horizon_days,
                samples=samples,
                coverage=coverage,
                cross_sectional_ic=cross_ic[0],
                cross_sectional_std=cross_ic[1],
                cross_sectional_sign=cross_ic[2],
                time_series_ic=series_ic[0],
                time_series_std=series_ic[1],
                time_series_sign=series_ic[2],
            )
        )
    return diagnostics
