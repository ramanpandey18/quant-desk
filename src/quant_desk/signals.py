from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from quant_desk.constants import RESOLUTION_SECONDS
from quant_desk.modeling import (
    DEFAULT_GBM_ITERATIONS,
    DEFAULT_GBM_LEARNING_RATE,
    DEFAULT_GBM_LEAVES,
    _as_float,
    _as_utc,
    _column_index,
    _matrix,
    select_decision_rows,
)


@dataclass(frozen=True, slots=True)
class Signal:
    symbol: str
    resolution: str
    decision_ts: datetime
    horizon_days: int
    expected_return: float
    probability_up: float
    atr_pct: float | None
    train_rows: int


def _model_iterations(iterations: int) -> int:
    return max(iterations, 10)


def build_signals(
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    horizon_days: int,
    decision_time_utc: time | None = None,
    min_train_rows: int = 200,
    gbm_iterations: int = DEFAULT_GBM_ITERATIONS,
    gbm_learning_rate: float = DEFAULT_GBM_LEARNING_RATE,
    gbm_leaves: int = DEFAULT_GBM_LEAVES,
    as_of: datetime | None = None,
) -> list[Signal]:
    if min_train_rows <= 0:
        raise ValueError("min_train_rows must be positive")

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
    as_of_utc: datetime | None = None
    if as_of is not None:
        as_of_utc = _as_utc(as_of)
        rows = [
            row
            for row in rows
            if _as_utc(row[ts_index])
            + timedelta(seconds=RESOLUTION_SECONDS[str(row[resolution_index])])
            <= as_of_utc
        ]
    if not rows:
        return []

    effective_decision_time = decision_time_utc
    if decision_time_utc is not None and as_of_utc is not None:
        scheduled = datetime.combine(as_of_utc.date(), decision_time_utc, tzinfo=UTC)
        if scheduled > as_of_utc:
            effective_decision_time = time(
                as_of_utc.hour,
                as_of_utc.minute,
                as_of_utc.second,
            )

    if effective_decision_time is None:
        timed_rows = [(row[ts_index], row) for row in rows]
    else:
        selected_rows, decision_times = select_decision_rows(
            rows,
            ts_index=ts_index,
            symbol_index=symbol_index,
            resolution_index=resolution_index,
            decision_time_utc=effective_decision_time,
        )
        timed_rows = list(zip(decision_times, selected_rows, strict=True))
    if as_of_utc is not None:
        timed_rows = [
            (timestamp, row)
            for timestamp, row in timed_rows
            if timestamp <= as_of_utc
        ]
    if not timed_rows:
        return []

    latest_ts = max(timestamp for timestamp, _ in timed_rows)
    cutoff = latest_ts - timedelta(days=horizon_days)
    predict_rows = [
        (row[symbol_index], row)
        for timestamp, row in timed_rows
        if timestamp == latest_ts
    ]

    training: dict[object, list[tuple[datetime, Sequence[object]]]] = defaultdict(list)
    for timestamp, row in timed_rows:
        if timestamp > cutoff or _as_float(row[label_index]) is None:
            continue
        training[row[resolution_index]].append((timestamp, row))

    excluded_columns = {"venue", "symbol", "resolution", "ts"}
    feature_indices = [
        index
        for index, name in enumerate(columns)
        if name not in excluded_columns and not name.startswith("label_")
    ]
    atr_index = columns.index("atr_pct_14") if "atr_pct_14" in columns else None

    by_resolution: dict[object, list[tuple[object, Sequence[object]]]] = defaultdict(list)
    for symbol, row in predict_rows:
        by_resolution[row[resolution_index]].append((symbol, row))

    iterations = _model_iterations(gbm_iterations)
    signals: list[Signal] = []
    for resolution, entries in by_resolution.items():
        history = sorted(training.get(resolution, []), key=lambda item: item[0])
        if len(history) < min_train_rows:
            continue

        train_rows = [item[1] for item in history]
        labels = np.array(
            [
                value if (value := _as_float(item[label_index])) is not None else np.nan
                for item in train_rows
            ],
            dtype=float,
        )
        valid = ~np.isnan(labels)
        if valid.sum() < min_train_rows:
            continue
        features = _matrix(train_rows, feature_indices)[valid]
        targets = labels[valid]

        regressor = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=iterations,
            learning_rate=gbm_learning_rate,
            max_leaf_nodes=gbm_leaves,
            l2_regularization=1.0,
            random_state=42,
        )
        regressor.fit(features, targets)
        expected = regressor.predict(_matrix([row for _, row in entries], feature_indices))

        direction = (targets > 0).astype(int)
        if len(set(direction.tolist())) < 2:
            probabilities = np.full(len(entries), float(direction[0]))
        else:
            classifier = CalibratedClassifierCV(
                estimator=HistGradientBoostingClassifier(
                    max_iter=iterations,
                    learning_rate=gbm_learning_rate,
                    max_leaf_nodes=gbm_leaves,
                    l2_regularization=1.0,
                    random_state=42,
                ),
                method="sigmoid",
                cv=TimeSeriesSplit(n_splits=3),
            )
            classifier.fit(features, direction)
            probabilities = classifier.predict_proba(
                _matrix([row for _, row in entries], feature_indices)
            )[:, 1]

        for (symbol, _), expected_return, probability_up in zip(
            entries, expected, probabilities, strict=True
        ):
            signals.append(
                Signal(
                    symbol=str(symbol),
                    resolution=str(resolution),
                    decision_ts=latest_ts,
                    horizon_days=horizon_days,
                    expected_return=float(expected_return),
                    probability_up=float(probability_up),
                    atr_pct=(
                        _as_float(row[atr_index]) if atr_index is not None else None
                    ),
                    train_rows=len(train_rows),
                )
            )
    return signals
