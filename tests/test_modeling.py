from __future__ import annotations

import math
from datetime import UTC, datetime, time, timedelta

import pytest

from quant_desk.modeling import decision_timestamp, evaluate_walk_forward, make_folds


def test_make_folds_purges_label_horizon() -> None:
    timestamps = [
        datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index)
        for index in range(400)
    ]
    folds = make_folds(
        timestamps,
        horizon_days=7,
        n_folds=2,
        test_days=30,
        min_train_days=180,
    )

    assert len(folds) == 2
    assert folds[0].train_start == datetime(2026, 1, 1, tzinfo=UTC)
    for fold in folds:
        assert fold.train_end == fold.test_start - timedelta(days=7)
        assert fold.test_start < fold.test_end
    assert folds[0].test_end < folds[1].test_start


def _dataset() -> tuple[list[str], list[tuple[object, ...]]]:
    columns = ["symbol", "resolution", "ts", "ret_1d", "label_ret_1d"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for index in range(400):
        label = (index % 7 - 3) / 100
        rows.append(("BTCUSD", "1d", start + timedelta(days=index), label, label))
    return columns, rows


def test_walk_forward_baselines_and_metrics() -> None:
    columns, rows = _dataset()
    results = evaluate_walk_forward(
        columns,
        rows,
        horizon_days=1,
        n_folds=1,
        test_days=30,
        min_train_days=180,
        baselines=("zero", "mean", "momentum"),
    )

    fold_results = {result.baseline: result for result in results if result.fold is not None}
    overall = {result.baseline: result for result in results if result.fold is None}

    assert set(fold_results) == {"zero", "mean", "momentum"}
    assert set(overall) == {"zero", "mean", "momentum"}
    assert fold_results["zero"].direction_accuracy is None
    assert fold_results["momentum"].mae == 0.0
    assert fold_results["momentum"].direction_accuracy == 1.0
    assert overall["momentum"].ic == pytest.approx(1.0)
    assert overall["momentum"].rank_ic == pytest.approx(1.0)


def test_walk_forward_requires_known_baseline() -> None:
    columns, rows = _dataset()
    with pytest.raises(ValueError, match="unknown baselines"):
        evaluate_walk_forward(
            columns,
            rows,
            horizon_days=1,
            baselines=("unknown",),
        )


def test_decision_timestamp_uses_latest_closed_bar() -> None:
    decision_time = time(15, 30)
    assert decision_timestamp(
        datetime(2026, 1, 1, 8, tzinfo=UTC), "4h", decision_time
    ) == datetime(2026, 1, 1, 15, 30, tzinfo=UTC)
    assert decision_timestamp(
        datetime(2026, 1, 1, 12, tzinfo=UTC), "4h", decision_time
    ) == datetime(2026, 1, 2, 15, 30, tzinfo=UTC)
    assert decision_timestamp(
        datetime(2026, 1, 1, tzinfo=UTC), "1d", decision_time
    ) == datetime(2026, 1, 2, 15, 30, tzinfo=UTC)


def test_decision_grid_keeps_one_row_per_resolution() -> None:
    columns = ["symbol", "resolution", "ts", "ret_1d", "label_ret_1d"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows: list[tuple[object, ...]] = []
    for day in range(400):
        for hour in (0, 4, 8, 12, 16, 20):
            ts = start + timedelta(days=day, hours=hour)
            rows.append(("BTCUSD", "4h", ts, 0.01, 0.01))
        ts = start + timedelta(days=day)
        rows.append(("BTCUSD", "1d", ts, 0.01, 0.01))

    results = evaluate_walk_forward(
        columns,
        rows,
        horizon_days=1,
        n_folds=1,
        test_days=30,
        min_train_days=180,
        baselines=("zero",),
        decision_time_utc=time(15, 30),
    )

    overall = [result for result in results if result.fold is None]
    assert len(overall) == 1
    assert overall[0].test_rows == 60


def test_gbm_learns_nonlinear_relation() -> None:
    columns = [
        "symbol",
        "resolution",
        "ts",
        "signal_a",
        "signal_b",
        "label_ret_1d",
    ]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows: list[tuple[object, ...]] = []
    for index in range(400):
        first = math.sin(index / 10)
        second = math.cos(index / 7)
        label = 2.0 * first * first - 0.5 * second
        rows.append(
            (
                "BTCUSD",
                "1d",
                start + timedelta(days=index),
                first,
                second,
                label,
            )
        )

    results = evaluate_walk_forward(
        columns,
        rows,
        horizon_days=1,
        n_folds=1,
        test_days=30,
        min_train_days=180,
        baselines=("gbm",),
        gbm_iterations=100,
        gbm_learning_rate=0.1,
        gbm_leaves=15,
    )

    overall = [result for result in results if result.fold is None]
    assert len(overall) == 1
    assert overall[0].mae is not None
    assert overall[0].mae < 0.1
    assert overall[0].ic is not None
    assert overall[0].ic > 0.9


def test_ridge_learns_linear_relation() -> None:
    columns = [
        "symbol",
        "resolution",
        "ts",
        "signal_a",
        "signal_b",
        "label_ret_1d",
    ]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows: list[tuple[object, ...]] = []
    for index in range(400):
        first = math.sin(index / 10)
        second = math.cos(index / 7)
        label = 0.5 * first - 0.25 * second
        rows.append(
            (
                "BTCUSD",
                "1d",
                start + timedelta(days=index),
                first,
                second,
                label,
            )
        )

    results = evaluate_walk_forward(
        columns,
        rows,
        horizon_days=1,
        n_folds=1,
        test_days=30,
        min_train_days=180,
        baselines=("ridge",),
        ridge_alpha=1e-6,
    )

    overall = [result for result in results if result.fold is None]
    assert len(overall) == 1
    assert overall[0].mae is not None
    assert overall[0].mae < 1e-4
    assert overall[0].ic is not None
    assert overall[0].ic > 0.99
