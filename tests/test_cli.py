from __future__ import annotations

from datetime import UTC, datetime

import pytest

from quant_desk.cli import build_parser, parse_when, recommendation_payload, resolve_window
from quant_desk.portfolio import Recommendation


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
    assert args.fee_bps == 5.0
    assert args.slippage_bps == 3.0
    assert args.json is False


def test_recommendation_payload_marks_no_trade() -> None:
    payload = recommendation_payload([], horizon_days=7, capital=100000.0)
    assert payload["status"] == "ok"
    assert payload["no_trade"] is True
    assert payload["recommendations"] == []
    assert payload["decision_ts"] is None


def test_recommendation_payload_serializes_trade() -> None:
    recommendation = Recommendation(
        symbol="BTCUSD",
        side="long",
        resolution="1d",
        decision_ts=datetime(2026, 1, 1, 15, 30, tzinfo=UTC),
        entry=100.0,
        stop=96.0,
        target=108.0,
        stop_pct=0.04,
        target_pct=0.08,
        notional=5000.0,
        weight=0.05,
        expected_return=0.02,
        probability_up=0.6,
    )
    payload = recommendation_payload(
        [recommendation],
        horizon_days=7,
        capital=100000.0,
    )
    assert payload["decision_ts"] == "2026-01-01T15:30:00+00:00"
    assert payload["no_trade"] is False
    assert payload["recommendations"] == [
        {
            "symbol": "BTCUSD",
            "side": "long",
            "resolution": "1d",
            "entry": 100.0,
            "stop": 96.0,
            "target": 108.0,
            "stop_pct": 0.04,
            "target_pct": 0.08,
            "notional": 5000.0,
            "weight": 0.05,
            "expected_return": 0.02,
            "probability_up": 0.6,
        }
    ]


def test_analyze_parser_defaults() -> None:
    args = build_parser().parse_args(["analyze", "BTC"])
    assert args.asset == "BTC"
    assert args.horizon == 7
    assert args.decision_time.isoformat() == "15:30:00"
    assert args.min_train_rows == 200
    assert args.json is False
    assert args.add is False
    assert args.years == 3.0
    assert args.refresh is False
    assert args.refresh_days == 30


def test_paper_parser_defaults() -> None:
    args = build_parser().parse_args(["paper", "list"])
    assert args.paper_command == "list"
    assert args.open is False


def test_paper_parser_evaluate() -> None:
    args = build_parser().parse_args(["paper", "evaluate"])
    assert args.paper_command == "evaluate"


def test_paper_parser_take_and_skip() -> None:
    args = build_parser().parse_args(["paper", "take", "BTCUSD", "--notes", "x"])
    assert args.paper_command == "take"
    assert args.symbol == "BTCUSD"
    assert args.notes == "x"
    args = build_parser().parse_args(["paper", "skip", "ETHUSD", "--reason", "y"])
    assert args.paper_command == "skip"
    assert args.reason == "y"


def test_paper_report_parser_scope() -> None:
    args = build_parser().parse_args(["paper", "report", "--scope", "taken"])
    assert args.paper_command == "report"
    assert args.scope == "taken"


def test_brief_parser_defaults() -> None:
    args = build_parser().parse_args(["brief"])
    assert args.command == "brief"
    assert args.capital == 100000.0
    assert args.min_probability == 0.55


def test_quality_parser_supports_derivative_dataset() -> None:
    args = build_parser().parse_args(["quality", "--dataset", "derivatives", "--symbols", "BTCUSD"])
    assert args.dataset == "derivatives"
    assert args.symbols == ["BTCUSD"]


def test_nightly_parser_defaults() -> None:
    args = build_parser().parse_args(["nightly"])
    assert args.refresh_days == 30
    assert args.horizon == 7
    assert args.decision_time.isoformat() == "15:30:00"
    assert args.save is True
    assert args.ingest_context is True
    assert args.notify is False
    assert args.fee_bps == 5.0
    assert args.slippage_bps == 3.0
