from __future__ import annotations

from datetime import UTC, datetime

import pytest

from quant_desk.cli import build_parser, parse_when, resolve_window


def test_common_options_work_after_subcommand() -> None:
    args = build_parser().parse_args(["coverage", "--data-dir", "/tmp/quant-desk"])
    assert args.data_dir == "/tmp/quant-desk"


def test_parse_when_treats_naive_dates_as_utc() -> None:
    assert parse_when("2026-01-01") == datetime(2026, 1, 1, tzinfo=UTC)


def test_resolve_window_rejects_reversed_dates() -> None:
    with pytest.raises(ValueError, match="start must be before end"):
        resolve_window(start="2026-02-01", end="2026-01-01", years=1)


def test_resolve_window_uses_years() -> None:
    start, end = resolve_window(start=None, end="2026-01-01", years=1)
    assert end == datetime(2026, 1, 1, tzinfo=UTC)
    assert (end - start).days >= 365


def test_evaluate_parser_defaults() -> None:
    args = build_parser().parse_args(["evaluate"])
    assert args.horizon == 7
    assert args.n_folds == 3
    assert args.test_days == 30
    assert args.min_train_days == 180
    assert args.baselines == ["zero", "mean", "momentum", "ridge", "gbm"]
    assert args.decision_time.isoformat() == "15:30:00"
    assert args.ridge_alpha == 1.0
    assert args.gbm_iterations == 200
    assert args.gbm_learning_rate == 0.05
    assert args.gbm_leaves == 31


def test_diagnostics_parser_defaults() -> None:
    args = build_parser().parse_args(["diagnostics"])
    assert args.horizon == 7
    assert args.decision_time.isoformat() == "15:30:00"
    assert args.min_obs == 3
    assert args.top == 20


def test_signals_parser_defaults() -> None:
    args = build_parser().parse_args(["signals"])
    assert args.horizon == 7
    assert args.decision_time.isoformat() == "15:30:00"
    assert args.min_train_rows == 200
    assert args.gbm_iterations == 200


def test_recommend_parser_defaults() -> None:
    args = build_parser().parse_args(["recommend"])
    assert args.capital == 100000.0
    assert args.deployment == 0.05
    assert args.max_positions == 3
    assert args.max_total_loss == 0.02
    assert args.decision_time.isoformat() == "15:30:00"
    assert args.save is False
    assert args.notify is False


def test_paper_parser_defaults() -> None:
    args = build_parser().parse_args(["paper", "list"])
    assert args.paper_command == "list"
    assert args.open is False


def test_paper_parser_evaluate() -> None:
    args = build_parser().parse_args(["paper", "evaluate"])
    assert args.paper_command == "evaluate"


def test_quality_parser_supports_derivative_dataset() -> None:
    args = build_parser().parse_args(
        ["quality", "--dataset", "derivatives", "--symbols", "BTCUSD"]
    )
    assert args.dataset == "derivatives"
    assert args.symbols == ["BTCUSD"]
