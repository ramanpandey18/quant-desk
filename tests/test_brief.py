from __future__ import annotations

from datetime import UTC, datetime, timedelta

from quant_desk.brief import (
    MarketBrief,
    NearMiss,
    _market_tone,
    _news_tags,
    _trade_thesis,
    build_market_brief,
    format_market_brief,
)
from quant_desk.config import SymbolConfig, UniverseConfig
from quant_desk.indicators import MovingAverageSnapshot
from quant_desk.models import Candle, DecisionLogEntry, NewsItem
from quant_desk.portfolio import Recommendation, RiskConfig
from quant_desk.readiness import ReadinessCheck
from quant_desk.storage import Storage

DECISION = datetime(2026, 1, 2, 15, 30, tzinfo=UTC)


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


def _recommendation() -> Recommendation:
    return Recommendation(
        symbol="BTCUSD",
        side="long",
        resolution="1d",
        decision_ts=DECISION,
        entry=100.0,
        stop=96.0,
        target=108.0,
        stop_pct=0.04,
        target_pct=0.08,
        notional=5000.0,
        weight=0.05,
        expected_return=0.02,
        probability_up=0.7,
    )


def _decision() -> DecisionLogEntry:
    return DecisionLogEntry(
        decision_ts=DECISION,
        symbol="BTCUSD",
        expected_return=0.02,
        probability_up=0.7,
        atr_pct=0.03,
        resolutions=("1d",),
        tradeable=True,
        side="long",
        resolution="1d",
        reason="selected",
        recorded_at=DECISION,
    )


def _candles() -> list[Candle]:
    start = datetime(2025, 4, 1, tzinfo=UTC)
    return [
        Candle(
            symbol="BTCUSD",
            resolution="1d",
            ts=start + timedelta(days=index),
            open=100.0 + index,
            high=100.0 + index,
            low=100.0 + index,
            close=100.0 + index,
            volume=1.0,
        )
        for index in range(250)
    ]


def test_build_and_format_market_brief(tmp_path, monkeypatch) -> None:
    columns = [
        "symbol",
        "resolution",
        "ts",
        "ret_7d",
        "ema_trend_20_50",
        "funding_rate",
        "funding_z_30d",
        "oi_change_3d",
        "atr_pct_14",
        "vix",
        "dxy_change_5d",
        "spx_ret_5d",
        "fear_greed",
    ]
    rows = [
        (
            "BTCUSD",
            "1d",
            datetime(2026, 1, 1, tzinfo=UTC),
            0.06,
            0.1,
            0.0001,
            0.3,
            0.04,
            0.03,
            17.0,
            -0.002,
            0.02,
            62.0,
        )
    ]
    monkeypatch.setattr(
        Storage,
        "read_training_dataset",
        lambda self, **kwargs: (columns, rows),
    )
    monkeypatch.setattr(
        "quant_desk.brief.check_nightly_readiness",
        lambda *args, **kwargs: ReadinessCheck((), ("minor warning",)),
    )
    with Storage(tmp_path / "test.duckdb") as storage:
        storage.upsert_candles(_candles())
        storage.save_paper_recommendations([_recommendation()], horizon_days=7)
        storage.save_decision_log([_decision()])
        brief = build_market_brief(
            storage,
            _universe(),
            RiskConfig(),
            now=DECISION + timedelta(hours=1),
        )
    assert len(brief.actionable) == 1
    assert brief.actionable[0].recommendation.symbol == "BTCUSD"
    assert any("Model:" in line for line in brief.actionable[0].support)
    assert any("Long-term trend" in line for line in brief.actionable[0].support)
    assert "minor warning" in " ".join(brief.warnings)
    assert len(brief.trends) == 1
    assert brief.trends[0].cross == "golden"
    text = format_market_brief(brief)
    assert "PROJECT DECISION: TRADE" in text
    assert "REASON: 1 actionable candidate(s)" in text
    assert "COINS:" in text
    assert "BTCUSD: TRADE" in text
    assert "SMA50" in text
    assert "SMA200" in text
    assert "No orders were placed" in text


def test_format_market_brief_project_decision_no_trade() -> None:
    brief = MarketBrief(
        generated_at=DECISION,
        decision_ts=DECISION,
        last_run=None,
        readiness=ReadinessCheck((), ()),
        long_count=0,
        short_count=0,
        neutral_count=1,
        average_expected=-0.01,
        tone="risk-off",
        tone_details=("VIX 21 (elevated)",),
        actionable=(),
        near_misses=(
            NearMiss(decision=_decision(), reason="short probability below threshold"),
        ),
        trends=(
            MovingAverageSnapshot(
                symbol="BTCUSD",
                resolution="1d",
                as_of=DECISION,
                bar_ts=DECISION - timedelta(days=1),
                price=80.0,
                sma_50=85.0,
                sma_200=90.0,
                price_vs_sma_50=80.0 / 85.0 - 1.0,
                price_vs_sma_200=80.0 / 90.0 - 1.0,
                sma_trend_50_200=85.0 / 90.0 - 1.0,
            ),
        ),
        news=(),
        warnings=(),
    )
    text = format_market_brief(brief)
    assert "PROJECT DECISION: NO TRADE" in text
    assert "REASON: No clean trades. The closest rejected signals are listed below." in text
    assert "COINS:" in text
    assert "BTCUSD: NO TRADE" in text


def test_trade_thesis_flags_sma_conflict() -> None:
    snapshot = MovingAverageSnapshot(
        symbol="BTCUSD",
        resolution="1d",
        as_of=DECISION,
        bar_ts=DECISION - timedelta(days=1),
        price=80.0,
        sma_50=85.0,
        sma_200=90.0,
        price_vs_sma_50=80.0 / 85.0 - 1.0,
        price_vs_sma_200=80.0 / 90.0 - 1.0,
        sma_trend_50_200=85.0 / 90.0 - 1.0,
    )
    support, cautions = _trade_thesis(
        _recommendation(),
        _decision(),
        {("BTCUSD", "1d"): {}},
        tone="mixed",
        tone_details=(),
        ma_snapshot=snapshot,
    )
    assert not any("Long-term trend" in line for line in support)
    assert any("Long-term trend is not aligned" in line for line in cautions)
    assert any("wrong side of SMA50" in line for line in cautions)


def test_news_tags_coin_and_macro() -> None:
    item = NewsItem(
        item_id="1",
        source="MarketWatch",
        title="Bitcoin rallies as the Fed signals rate cuts",
        link="https://example.com",
        published_at=DECISION,
        summary="Crypto traders watch the dollar and Treasury yields.",
    )
    assert _news_tags(item) == ("BTCUSD", "macro")


def test_market_tone_detects_risk_on() -> None:
    tone, details = _market_tone(
        {
            "vix": 16.0,
            "dxy_change_5d": -0.01,
            "spx_ret_5d": 0.02,
        },
        {"fear_greed": 65.0},
    )
    assert tone == "risk-on"
    assert any("VIX" in line for line in details)


def test_trade_thesis_puts_conflicting_trend_in_cautions() -> None:
    support, cautions = _trade_thesis(
        _recommendation(),
        _decision(),
        {
            ("BTCUSD", "1d"): {
                "ret_7d": -0.04,
                "ema_trend_20_50": -0.1,
                "funding_rate": 0.0001,
                "oi_change_3d": 0.03,
                "atr_pct_14": 0.03,
            }
        },
        tone="risk-off",
        tone_details=("VIX 21",),
    )
    assert not any("Trend/momentum" in line for line in support)
    assert any("not aligned" in line for line in cautions)
    assert any("risk-off" in line for line in cautions)
