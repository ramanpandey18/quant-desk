from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from quant_desk.constants import RESOLUTION_SECONDS

BASELINES = ("zero", "mean", "momentum", "ridge", "gbm")
DEFAULT_RIDGE_ALPHA = 1.0
DEFAULT_GBM_ITERATIONS = 200
DEFAULT_GBM_LEARNING_RATE = 0.05
DEFAULT_GBM_LEAVES = 31


@dataclass(frozen=True, slots=True)
class Fold:
    index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime


@dataclass(frozen=True, slots=True)
class Evaluation:
    baseline: str
    horizon_days: int
    fold: int | None
    train_rows: int
    test_rows: int
    mae: float | None
    rmse: float | None
    direction_accuracy: float | None
    ic: float | None
    rank_ic: float | None
    test_start: datetime | None = None
    test_end: datetime | None = None


def make_folds(
    timestamps: Sequence[datetime],
    *,
    horizon_days: int,
    n_folds: int = 3,
    test_days: int = 30,
    min_train_days: int = 180,
) -> list[Fold]:
    if horizon_days <= 0 or n_folds <= 0 or test_days <= 0 or min_train_days <= 0:
        raise ValueError("horizon, folds, test_days, and min_train_days must be positive")
    dates = sorted({timestamp.date() for timestamp in timestamps})
    if not dates:
        return []

    first_date = dates[0]
    final_date = dates[-1]
    folds: list[Fold] = []
    for index in range(n_folds):
        test_end_date = final_date - timedelta(days=(n_folds - 1 - index) * test_days)
        test_start_date = test_end_date - timedelta(days=test_days - 1)
        test_start = datetime.combine(test_start_date, time.min, tzinfo=UTC)
        test_end = datetime.combine(test_end_date, time.max, tzinfo=UTC)
        train_end = test_start - timedelta(days=horizon_days)
        train_start = datetime.combine(first_date, time.min, tzinfo=UTC)
        if train_end < train_start + timedelta(days=min_train_days):
            continue
        folds.append(
            Fold(
                index=len(folds) + 1,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return folds


def decision_timestamp(
    bar_ts: datetime,
    resolution: str,
    decision_time_utc: time,
) -> datetime:
    if resolution not in RESOLUTION_SECONDS:
        raise ValueError(f"unknown resolution: {resolution}")
    bar_close = bar_ts + timedelta(seconds=RESOLUTION_SECONDS[resolution])
    decision = datetime.combine(bar_close.date(), decision_time_utc, tzinfo=UTC)
    if decision < bar_close:
        decision += timedelta(days=1)
    return decision


def _select_decision_rows(
    rows: Sequence[Sequence[object]],
    *,
    ts_index: int,
    symbol_index: int,
    resolution_index: int,
    decision_time_utc: time,
) -> tuple[list[Sequence[object]], list[datetime]]:
    latest: dict[tuple[datetime, object, object], tuple[datetime, Sequence[object]]] = {}
    for row in rows:
        ts = _as_utc(row[ts_index])
        decision = decision_timestamp(ts, str(row[resolution_index]), decision_time_utc)
        key = (decision, row[symbol_index], row[resolution_index])
        current = latest.get(key)
        if current is None or ts > current[0]:
            latest[key] = (ts, row)
    ordered = sorted(latest.items(), key=lambda item: item[0][0])
    return (
        [item[1][1] for item in ordered],
        [item[0][0] for item in ordered],
    )


def _column_index(columns: Sequence[str], name: str) -> int:
    try:
        return columns.index(name)
    except ValueError as exc:
        raise ValueError(f"missing dataset column: {name}") from exc


def _as_utc(value: object) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"expected datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
            end += 1
        rank = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            ranks[order[position]] = rank
        index = end + 1
    return ranks


def _correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    try:
        return statistics.correlation(left, right)
    except (statistics.StatisticsError, ValueError):
        return None


def _metrics(
    actual: Sequence[float],
    predicted: Sequence[float | None],
) -> tuple[
    int,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    pairs = [
        (truth, prediction)
        for truth, prediction in zip(actual, predicted, strict=True)
        if math.isfinite(truth) and prediction is not None and math.isfinite(prediction)
    ]
    if not pairs:
        return 0, None, None, None, None, None

    truths = [truth for truth, _ in pairs]
    predictions = [prediction for _, prediction in pairs]
    mae = statistics.fmean(abs(truth - prediction) for truth, prediction in pairs)
    rmse = math.sqrt(statistics.fmean((truth - prediction) ** 2 for truth, prediction in pairs))
    directional = [
        (truth, prediction) for truth, prediction in pairs if prediction != 0
    ]
    direction_accuracy = (
        sum(1 for truth, prediction in directional if (truth >= 0) == (prediction >= 0))
        / len(directional)
        if directional
        else None
    )
    ic = _correlation(truths, predictions)
    rank_ic = _correlation(_ranks(truths), _ranks(predictions))
    return len(pairs), mae, rmse, direction_accuracy, ic, rank_ic


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [[*row[:], vector[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) < 1e-12:
            return [0.0] * size
        augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        pivot = augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] /= pivot
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]
    return [augmented[index][size] for index in range(size)]


def _ridge_predict(
    train_rows: Sequence[Sequence[object]],
    test_rows: Sequence[Sequence[object]],
    *,
    feature_indices: Sequence[int],
    label_index: int,
    alpha: float,
) -> list[float | None]:
    if not feature_indices:
        return [None] * len(test_rows)
    alpha = max(alpha, 1e-9)
    means: list[float] = []
    scales: list[float] = []
    for feature_index in feature_indices:
        values = [
            value
            for row in train_rows
            if (value := _as_float(row[feature_index])) is not None
        ]
        if values:
            mean = statistics.fmean(values)
            scale = statistics.pstdev(values)
            means.append(mean)
            scales.append(scale if scale > 0.0 else 1.0)
        else:
            means.append(0.0)
            scales.append(1.0)

    labels = [
        value
        for row in train_rows
        if (value := _as_float(row[label_index])) is not None
    ]
    if not labels:
        return [None] * len(test_rows)
    label_mean = statistics.fmean(labels)

    size = len(feature_indices)
    xtx = [[0.0] * size for _ in range(size)]
    xty = [0.0] * size
    for row in train_rows:
        label = _as_float(row[label_index])
        if label is None:
            continue
        features = [
            (value - means[index]) / scales[index]
            if (value := _as_float(row[feature_index])) is not None
            else 0.0
            for index, feature_index in enumerate(feature_indices)
        ]
        centered_label = label - label_mean
        for left in range(size):
            left_value = features[left]
            xty[left] += left_value * centered_label
            for right in range(left, size):
                xtx[left][right] += left_value * features[right]

    for left in range(size):
        for right in range(left):
            xtx[left][right] = xtx[right][left]
        xtx[left][left] += alpha
    coefficients = _solve_linear_system(xtx, xty)

    predictions: list[float | None] = []
    for row in test_rows:
        features = [
            (value - means[index]) / scales[index]
            if (value := _as_float(row[feature_index])) is not None
            else 0.0
            for index, feature_index in enumerate(feature_indices)
        ]
        predictions.append(
            label_mean
            + sum(coefficient * feature for coefficient, feature in zip(coefficients, features, strict=True))
        )
    return predictions


def _matrix(
    rows: Sequence[Sequence[object]],
    feature_indices: Sequence[int],
) -> np.ndarray:
    return np.array(
        [
            [
                value if (value := _as_float(row[index])) is not None else np.nan
                for index in feature_indices
            ]
            for row in rows
        ],
        dtype=float,
    )


def _gbm_predict(
    train_rows: Sequence[Sequence[object]],
    test_rows: Sequence[Sequence[object]],
    *,
    feature_indices: Sequence[int],
    label_index: int,
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
) -> list[float | None]:
    if not feature_indices:
        return [None] * len(test_rows)
    labels = np.array(
        [
            value if (value := _as_float(row[label_index])) is not None else np.nan
            for row in train_rows
        ],
        dtype=float,
    )
    valid = ~np.isnan(labels)
    if not valid.any():
        return [None] * len(test_rows)
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(_matrix(train_rows, feature_indices)[valid], labels[valid])
    predictions = model.predict(_matrix(test_rows, feature_indices))
    return [float(value) for value in predictions]


def _predict_mean(
    train_rows: Sequence[Sequence[object]],
    test_rows: Sequence[Sequence[object]],
    *,
    symbol_index: int,
    resolution_index: int,
    label_index: int,
) -> list[float | None]:
    sums: dict[tuple[object, object], float] = defaultdict(float)
    counts: dict[tuple[object, object], int] = defaultdict(int)
    for row in train_rows:
        label = _as_float(row[label_index])
        if label is None:
            continue
        key = (row[symbol_index], row[resolution_index])
        sums[key] += label
        counts[key] += 1

    if not counts:
        return [0.0] * len(test_rows)
    global_mean = sum(sums.values()) / sum(counts.values())
    return [
        sums[key] / counts[key] if counts.get(key) else global_mean
        for key in ((row[symbol_index], row[resolution_index]) for row in test_rows)
    ]


def _predict_momentum(
    test_rows: Sequence[Sequence[object]],
    *,
    feature_index: int,
) -> list[float | None]:
    return [_as_float(row[feature_index]) for row in test_rows]


def evaluate_walk_forward(
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    horizon_days: int,
    n_folds: int = 3,
    test_days: int = 30,
    min_train_days: int = 180,
    baselines: Sequence[str] = BASELINES,
    decision_time_utc: time | None = None,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    gbm_iterations: int = DEFAULT_GBM_ITERATIONS,
    gbm_learning_rate: float = DEFAULT_GBM_LEARNING_RATE,
    gbm_leaves: int = DEFAULT_GBM_LEAVES,
) -> list[Evaluation]:
    unknown = sorted(set(baselines) - set(BASELINES))
    if unknown:
        raise ValueError(f"unknown baselines: {unknown}")
    if not baselines:
        return []

    label_name = f"label_ret_{horizon_days}d"
    label_index = _column_index(columns, label_name)
    symbol_index = _column_index(columns, "symbol")
    resolution_index = _column_index(columns, "resolution")
    ts_index = _column_index(columns, "ts")
    momentum_index = _column_index(columns, f"ret_{horizon_days}d") if "momentum" in baselines else None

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
        selected_rows, decision_times = _select_decision_rows(
            rows,
            ts_index=ts_index,
            symbol_index=symbol_index,
            resolution_index=resolution_index,
            decision_time_utc=decision_time_utc,
        )
        timed_rows = list(zip(decision_times, selected_rows, strict=True))

    folds = make_folds(
        [timestamp for timestamp, _ in timed_rows],
        horizon_days=horizon_days,
        n_folds=n_folds,
        test_days=test_days,
        min_train_days=min_train_days,
    )
    if not folds:
        return []

    excluded_columns = {"venue", "symbol", "resolution", "ts"}
    feature_indices = [
        index
        for index, name in enumerate(columns)
        if name not in excluded_columns and not name.startswith("label_")
    ]

    results: list[Evaluation] = []
    overall_truth: dict[str, list[float]] = defaultdict(list)
    overall_predictions: dict[str, list[float | None]] = defaultdict(list)
    overall_train_rows: dict[str, int] = defaultdict(int)

    for fold in folds:
        train_rows = [
            row
            for timestamp, row in timed_rows
            if fold.train_start <= timestamp <= fold.train_end
            and _as_float(row[label_index]) is not None
        ]
        test_rows = [
            row
            for timestamp, row in timed_rows
            if fold.test_start <= timestamp <= fold.test_end
            and _as_float(row[label_index]) is not None
        ]
        if not train_rows or not test_rows:
            continue

        actual = [_as_float(row[label_index]) for row in test_rows]
        actual_values = [value for value in actual if value is not None]
        for baseline in baselines:
            if baseline == "zero":
                predictions: list[float | None] = [0.0] * len(test_rows)
            elif baseline == "mean":
                predictions = _predict_mean(
                    train_rows,
                    test_rows,
                    symbol_index=symbol_index,
                    resolution_index=resolution_index,
                    label_index=label_index,
                )
            elif baseline == "ridge":
                predictions = _ridge_predict(
                    train_rows,
                    test_rows,
                    feature_indices=feature_indices,
                    label_index=label_index,
                    alpha=ridge_alpha,
                )
            elif baseline == "gbm":
                predictions = _gbm_predict(
                    train_rows,
                    test_rows,
                    feature_indices=feature_indices,
                    label_index=label_index,
                    max_iter=gbm_iterations,
                    learning_rate=gbm_learning_rate,
                    max_leaf_nodes=gbm_leaves,
                )
            else:
                assert momentum_index is not None
                predictions = _predict_momentum(
                    test_rows,
                    feature_index=momentum_index,
                )

            samples, mae, rmse, accuracy, ic, rank_ic = _metrics(actual_values, predictions)
            if samples == 0:
                continue
            results.append(
                Evaluation(
                    baseline=baseline,
                    horizon_days=horizon_days,
                    fold=fold.index,
                    train_rows=len(train_rows),
                    test_rows=samples,
                    mae=mae,
                    rmse=rmse,
                    direction_accuracy=accuracy,
                    ic=ic,
                    rank_ic=rank_ic,
                    test_start=fold.test_start,
                    test_end=fold.test_end,
                )
            )
            overall_truth[baseline].extend(actual_values)
            overall_predictions[baseline].extend(predictions)
            overall_train_rows[baseline] += len(train_rows)

    for baseline in baselines:
        samples, mae, rmse, accuracy, ic, rank_ic = _metrics(
            overall_truth[baseline],
            overall_predictions[baseline],
        )
        if samples == 0:
            continue
        results.append(
            Evaluation(
                baseline=baseline,
                horizon_days=horizon_days,
                fold=None,
                train_rows=overall_train_rows[baseline],
                test_rows=samples,
                mae=mae,
                rmse=rmse,
                direction_accuracy=accuracy,
                ic=ic,
                rank_ic=rank_ic,
            )
        )
    return results
