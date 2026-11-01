from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from quant_desk.modeling import evaluate_walk_forward, make_folds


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
