from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from quant_desk.diagnostics import feature_diagnostics


def test_cross_sectional_diagnostics_find_signal() -> None:
    columns = ["symbol", "resolution", "ts", "good", "noise", "label_ret_1d"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows: list[tuple[object, ...]] = []
    for day in range(50):
        for index in range(12):
            label = (index % 5 - 2) / 100 + day / 10000
            good = label * 2
            noise = ((index * 7 + day) % 11) / 10
            rows.append(
                (
                    f"SYM{index}",
                    "1d",
                    start + timedelta(days=day),
                    good,
                    noise,
                    label,
                )
            )

    diagnostics = {
        diag.feature: diag
        for diag in feature_diagnostics(columns, rows, horizon_days=1)
    }

    assert diagnostics["good"].cross_sectional_ic is not None
    assert diagnostics["good"].cross_sectional_ic > 0.99
    assert diagnostics["good"].cross_sectional_sign == 1.0
    assert diagnostics["good"].coverage == 1.0
    assert diagnostics["noise"].cross_sectional_ic is not None
    assert abs(diagnostics["noise"].cross_sectional_ic) < 0.5


def test_time_series_diagnostics_find_signal() -> None:
    columns = ["symbol", "resolution", "ts", "trend", "label_ret_1d"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        (
            "BTCUSD",
            "1d",
            start + timedelta(days=index),
            index / 100,
            index / 100,
        )
        for index in range(100)
    ]

    [diagnostic] = feature_diagnostics(columns, rows, horizon_days=1)

    assert diagnostic.time_series_ic is not None
    assert diagnostic.time_series_ic > 0.99
    assert diagnostic.time_series_sign == 1.0


def test_diagnostics_report_missing_coverage() -> None:
    columns = ["symbol", "resolution", "ts", "feature", "label_ret_1d"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        ("BTCUSD", "1d", start + timedelta(days=index), index if index % 2 else None, index)
        for index in range(10)
    ]

    [diagnostic] = feature_diagnostics(columns, rows, horizon_days=1)

    assert diagnostic.samples == 5
    assert diagnostic.coverage == 0.5


def test_diagnostics_require_enough_observations() -> None:
    columns = ["symbol", "resolution", "ts", "feature", "label_ret_1d"]
    with pytest.raises(ValueError, match="min_obs"):
        feature_diagnostics(columns, [], horizon_days=1, min_obs=1)
