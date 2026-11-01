from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

from quant_desk.models import FeatureValue, LabelValue
from quant_desk.storage import Storage


def _features(symbol: str, index: int) -> list[FeatureValue]:
    ts = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index)
    return [
        FeatureValue(symbol=symbol, resolution="1d", ts=ts, feature="ret_1d", value=index / 100),
        FeatureValue(symbol=symbol, resolution="1d", ts=ts, feature="vol_7d", value=index / 10),
    ]


def _labels(symbol: str, index: int) -> list[LabelValue]:
    ts = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index)
    return [
        LabelValue(
            symbol=symbol,
            resolution="1d",
            ts=ts,
            horizon_days=1,
            forward_return=0.01 + index / 1000,
        ),
        LabelValue(
            symbol=symbol,
            resolution="1d",
            ts=ts,
            horizon_days=3,
            forward_return=0.03 + index / 1000,
        ),
    ]


def test_training_dataset_exports_wide_parquet(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_features(
            [feature for index in range(2) for feature in _features("BTCUSD", index)]
            + [feature for index in range(2) for feature in _features("ETHUSD", index)]
        )
        storage.upsert_labels(
            [label for index in range(2) for label in _labels("BTCUSD", index)]
            + [label for index in range(2) for label in _labels("ETHUSD", index)]
        )
        path = storage.export_training_dataset(
            tmp_path / "training.parquet",
            symbols=["BTCUSD"],
            horizons=[1],
        )

    assert path.exists()
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT * FROM read_parquet(?) ORDER BY symbol, ts",
            [str(path)],
        ).fetchall()
        columns = [row[0] for row in con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [str(path)],
        ).fetchall()]
    finally:
        con.close()

    assert columns == [
        "venue",
        "symbol",
        "resolution",
        "ts",
        "ret_1d",
        "vol_7d",
        "label_ret_1d",
    ]
    assert len(rows) == 2
    assert rows[0][1] == "BTCUSD"
    assert rows[0][4] == 0.0
    assert rows[0][5] == 0.0
    assert rows[0][6] == 0.01
    assert rows[1][6] == 0.011


def test_training_dataset_requires_features(tmp_path: Path) -> None:
    with Storage(tmp_path / "test.duckdb") as storage, pytest.raises(
        ValueError,
        match="no feature values",
    ):
        storage.export_training_dataset(tmp_path / "training.parquet")
