from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import pytest

from quant_desk.config import Settings, SymbolConfig, UniverseConfig
from quant_desk.features import FeatureBuildResult
from quant_desk.ingestion.delta import DeltaIngestor
from quant_desk.models import IngestResult
from quant_desk.nightly import NightlyLockError, nightly_lock, run_nightly
from quant_desk.portfolio import RiskConfig
from quant_desk.readiness import ReadinessCheck
from quant_desk.signals import Signal
from quant_desk.storage import Storage

AS_OF = datetime(2026, 1, 2, 15, 30, tzinfo=UTC)


def _universe() -> UniverseConfig:
    return UniverseConfig(
        name="test",
        timeframes=["1d"],
        symbols=[
            SymbolConfig(
                symbol="BTCUSD",
                asset="BTC",
                tier="A",
                role="core",
                max_equity_pct=15,
            )
        ],
    )


def _success_ingest(self, **kwargs) -> list[IngestResult]:
    return [
        IngestResult(
            dataset="candles",
            symbol=kwargs["symbols"][0],
            resolution=kwargs["resolutions"][0],
            rows=10,
            status="success",
        )
    ]


def _success_features(self, **kwargs) -> list[FeatureBuildResult]:
    return [
        FeatureBuildResult(
            symbol=kwargs["symbols"][0],
            resolution=kwargs["resolutions"][0],
            features=10,
            labels=10,
            status="success",
        )
    ]


def _risk() -> RiskConfig:
    return RiskConfig(capital=100000.0)


def _run(storage: Storage, **overrides) -> object:
    values = {
        "refresh_days": 30,
        "horizon_days": 7,
        "decision_time_utc": time(15, 30),
        "min_train_rows": 100,
        "gbm_iterations": 10,
        "gbm_learning_rate": 0.05,
        "gbm_leaves": 5,
        "risk": _risk(),
        "save": True,
        "ingest_context": False,
        "fee_bps": 5.0,
        "slippage_bps": 3.0,
        "as_of": AS_OF,
    }
    values.update(overrides)
    return run_nightly(
        object(),
        storage,
        _universe(),
        Settings(data_dir=Path(storage.path).parent),
        **values,
    )


def test_nightly_records_successful_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DeltaIngestor, "backfill", _success_ingest)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", _success_ingest)
    monkeypatch.setattr(
        "quant_desk.nightly.FeatureBuilder.build",
        _success_features,
    )
    monkeypatch.setattr(
        Storage,
        "read_training_dataset",
        lambda self, **kwargs: ([], []),
    )
    monkeypatch.setattr(Storage, "latest_closes", lambda self, *args: {})
    monkeypatch.setattr("quant_desk.nightly.build_signals", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "quant_desk.nightly.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck((), ()),
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage)
        runs = storage.read_nightly_runs()

    assert result.status == "ok"
    assert result.saved == 0
    assert result.signals == 0
    assert result.warnings == ("no signals produced",)
    assert len(runs) == 1
    assert runs[0].status == "ok"


def test_nightly_records_failed_run(tmp_path, monkeypatch) -> None:
    def _fail(self, **kwargs):
        raise RuntimeError("delta unavailable")

    monkeypatch.setattr(DeltaIngestor, "backfill", _fail)

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage)
        runs = storage.read_nightly_runs()

    assert result.status == "failed"
    assert result.error == "delta unavailable"
    assert len(runs) == 1
    assert runs[0].status == "failed"
    assert runs[0].error == "delta unavailable"


def test_nightly_lock_rejects_overlap(tmp_path) -> None:
    path = tmp_path / "nightly.lock"
    with nightly_lock(path), pytest.raises(NightlyLockError), nightly_lock(path):
        pass


def test_nightly_result_is_recorded_before_failure(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DeltaIngestor, "backfill", _success_ingest)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", _success_ingest)
    monkeypatch.setattr(
        "quant_desk.nightly.FeatureBuilder.build",
        _success_features,
    )
    monkeypatch.setattr(
        Storage,
        "read_training_dataset",
        lambda self, **kwargs: ([], []),
    )
    monkeypatch.setattr(Storage, "latest_closes", lambda self, *args: {})
    monkeypatch.setattr(
        "quant_desk.nightly.build_signals",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("model failed")),
    )
    monkeypatch.setattr(
        "quant_desk.nightly.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck((), ()),
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage)
        runs = storage.read_nightly_runs()

    assert result.status == "failed"
    assert result.error == "model failed"
    assert len(runs) == 1
    assert runs[0].status == "failed"


def test_nightly_result_supports_frozen_time() -> None:
    assert AS_OF - timedelta(days=30) == datetime(2025, 12, 3, 15, 30, tzinfo=UTC)


def test_nightly_blocks_before_signals_on_readiness_errors(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DeltaIngestor, "backfill", _success_ingest)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", _success_ingest)
    monkeypatch.setattr(
        "quant_desk.nightly.FeatureBuilder.build",
        _success_features,
    )
    monkeypatch.setattr(
        "quant_desk.nightly.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck(("stale candles for BTCUSD 1d",), ()),
    )
    monkeypatch.setattr(
        "quant_desk.nightly.build_signals",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not run")),
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage)
        runs = storage.read_nightly_runs()

    assert result.status == "blocked"
    assert result.signals == 0
    assert result.recommendations == ()
    assert "readiness: stale candles for BTCUSD 1d" in result.warnings
    assert runs[0].status == "blocked"


def test_nightly_logs_tradeable_decision(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DeltaIngestor, "backfill", _success_ingest)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", _success_ingest)
    monkeypatch.setattr("quant_desk.nightly.FeatureBuilder.build", _success_features)
    monkeypatch.setattr(Storage, "read_training_dataset", lambda self, **kwargs: ([], []))
    monkeypatch.setattr(
        Storage,
        "latest_closes",
        lambda self, *args: {("BTCUSD", "1d"): 100.0},
    )
    monkeypatch.setattr(
        "quant_desk.nightly.build_signals",
        lambda *args, **kwargs: [
            Signal(
                symbol="BTCUSD",
                resolution="1d",
                decision_ts=AS_OF,
                horizon_days=7,
                expected_return=0.05,
                probability_up=0.7,
                atr_pct=0.02,
                train_rows=500,
            )
        ],
    )
    monkeypatch.setattr(
        "quant_desk.nightly.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck((), ()),
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage)
        entries = storage.read_decision_log()

    assert result.status == "ok"
    assert result.saved == 1
    assert len(entries) == 1
    assert entries[0].tradeable is True
    assert entries[0].side == "long"
    assert entries[0].reason == "selected"
    assert entries[0].resolutions == ("1d",)


def test_nightly_no_paper_keeps_decision_log(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DeltaIngestor, "backfill", _success_ingest)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", _success_ingest)
    monkeypatch.setattr("quant_desk.nightly.FeatureBuilder.build", _success_features)
    monkeypatch.setattr(Storage, "read_training_dataset", lambda self, **kwargs: ([], []))
    monkeypatch.setattr(
        Storage,
        "latest_closes",
        lambda self, *args: {("BTCUSD", "1d"): 100.0},
    )
    monkeypatch.setattr(
        "quant_desk.nightly.build_signals",
        lambda *args, **kwargs: [
            Signal(
                symbol="BTCUSD",
                resolution="1d",
                decision_ts=AS_OF,
                horizon_days=7,
                expected_return=0.05,
                probability_up=0.7,
                atr_pct=0.02,
                train_rows=500,
            )
        ],
    )
    monkeypatch.setattr(
        "quant_desk.nightly.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck((), ()),
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage, save_paper=False)
        entries = storage.read_decision_log()
        recommendations = storage.read_paper_recommendations()

    assert result.status == "ok"
    assert result.saved == 0
    assert len(entries) == 1
    assert entries[0].tradeable is True
    assert recommendations == []


def test_nightly_logs_threshold_rejection(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DeltaIngestor, "backfill", _success_ingest)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", _success_ingest)
    monkeypatch.setattr("quant_desk.nightly.FeatureBuilder.build", _success_features)
    monkeypatch.setattr(Storage, "read_training_dataset", lambda self, **kwargs: ([], []))
    monkeypatch.setattr(
        Storage,
        "latest_closes",
        lambda self, *args: {("BTCUSD", "1d"): 100.0},
    )
    monkeypatch.setattr(
        "quant_desk.nightly.build_signals",
        lambda *args, **kwargs: [
            Signal(
                symbol="BTCUSD",
                resolution="1d",
                decision_ts=AS_OF,
                horizon_days=7,
                expected_return=0.001,
                probability_up=0.51,
                atr_pct=0.02,
                train_rows=500,
            )
        ],
    )
    monkeypatch.setattr(
        "quant_desk.nightly.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck((), ()),
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage)
        entries = storage.read_decision_log()

    assert result.status == "ok"
    assert result.saved == 0
    assert len(entries) == 1
    assert entries[0].tradeable is False
    assert entries[0].side is None
    assert entries[0].reason == "threshold not met"


def test_nightly_no_save_skips_decision_log(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DeltaIngestor, "backfill", _success_ingest)
    monkeypatch.setattr(DeltaIngestor, "backfill_derivatives", _success_ingest)
    monkeypatch.setattr("quant_desk.nightly.FeatureBuilder.build", _success_features)
    monkeypatch.setattr(Storage, "read_training_dataset", lambda self, **kwargs: ([], []))
    monkeypatch.setattr(
        Storage,
        "latest_closes",
        lambda self, *args: {("BTCUSD", "1d"): 100.0},
    )
    monkeypatch.setattr(
        "quant_desk.nightly.build_signals",
        lambda *args, **kwargs: [
            Signal(
                symbol="BTCUSD",
                resolution="1d",
                decision_ts=AS_OF,
                horizon_days=7,
                expected_return=0.05,
                probability_up=0.7,
                atr_pct=0.02,
                train_rows=500,
            )
        ],
    )
    monkeypatch.setattr(
        "quant_desk.nightly.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck((), ()),
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        result = _run(storage, save=False)
        entries = storage.read_decision_log()

    assert result.status == "ok"
    assert result.saved == 0
    assert entries == []
