from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from quant_desk.analysis import (
    DERIVATIVE_FEATURES,
    MACRO_FEATURES,
    SENTIMENT_FEATURES,
    TECHNICAL_FEATURES,
)
from quant_desk.config import UniverseConfig
from quant_desk.constants import RESOLUTION_SECONDS
from quant_desk.indicators import MovingAverageSnapshot, moving_average_snapshot
from quant_desk.models import DecisionLogEntry, NewsItem, NightlyRun, utc_now
from quant_desk.portfolio import (
    AggregateSignal,
    Recommendation,
    RiskConfig,
    build_recommendations,
)
from quant_desk.readiness import ReadinessCheck, check_nightly_readiness
from quant_desk.storage import Storage

COIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "BTCUSD": ("BITCOIN", "BTC"),
    "ETHUSD": ("ETHEREUM", "ETHER", "ETH"),
    "XAUTUSD": ("XAUT", "GOLD", "XAU"),
    "SOLUSD": ("SOLANA", "SOL"),
    "ZECUSD": ("ZCASH", "ZEC"),
    "AAVEUSD": ("AAVE",),
    "UNIUSD": ("UNISWAP",),
    "DOGEUSD": ("DOGECOIN", "DOGE"),
    "AVAXUSD": ("AVALANCHE", "AVAX"),
    "LINKUSD": ("CHAINLINK",),
    "NEARUSD": ("NEAR PROTOCOL",),
    "XMRUSD": ("MONERO", "XMR"),
}
MACRO_KEYWORDS = (
    "FED",
    "FEDERAL RESERVE",
    "INFLATION",
    "TREASURY",
    "YIELD",
    "RATE",
    "STOCKS",
    "S&P",
    "NASDAQ",
    "OIL",
    "DOLLAR",
)


@dataclass(frozen=True, slots=True)
class BriefTrade:
    recommendation: Recommendation
    decision: DecisionLogEntry
    support: tuple[str, ...]
    cautions: tuple[str, ...]
    preview: bool = False


@dataclass(frozen=True, slots=True)
class NearMiss:
    decision: DecisionLogEntry
    reason: str


@dataclass(frozen=True, slots=True)
class TaggedNews:
    item: NewsItem
    tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MarketBrief:
    generated_at: datetime
    decision_ts: datetime | None
    last_run: NightlyRun | None
    readiness: ReadinessCheck
    long_count: int
    short_count: int
    neutral_count: int
    average_expected: float
    tone: str
    tone_details: tuple[str, ...]
    actionable: tuple[BriefTrade, ...]
    near_misses: tuple[NearMiss, ...]
    trends: tuple[MovingAverageSnapshot, ...]
    news: tuple[TaggedNews, ...]
    warnings: tuple[str, ...]

    @property
    def verdict(self) -> str:
        if self.actionable:
            return (
                f"{len(self.actionable)} actionable candidate(s); "
                "manual review required before any paper entry."
            )
        if self.near_misses:
            return "No clean trades. The closest rejected signals are listed below."
        return "No-trade day. Thresholds were not met across the universe."


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _feature_snapshots(
    columns: list[str],
    rows: list[tuple[object, ...]],
    *,
    as_of: datetime,
) -> dict[tuple[str, str], dict[str, float | None]]:
    indexes = {name: position for position, name in enumerate(columns)}
    symbol_index = indexes["symbol"]
    resolution_index = indexes["resolution"]
    ts_index = indexes["ts"]
    wanted = {
        *TECHNICAL_FEATURES,
        *DERIVATIVE_FEATURES,
        *MACRO_FEATURES,
        *SENTIMENT_FEATURES,
    }
    selected: dict[tuple[str, str], tuple[datetime, tuple[object, ...]]] = {}
    for row in rows:
        symbol = str(row[symbol_index])
        resolution = str(row[resolution_index])
        ts = row[ts_index]
        if not isinstance(ts, datetime):
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        close = ts + timedelta(seconds=RESOLUTION_SECONDS[resolution])
        if close > as_of:
            continue
        key = (symbol, resolution)
        current = selected.get(key)
        if current is None or ts > current[0]:
            selected[key] = (ts, row)
    snapshots: dict[tuple[str, str], dict[str, float | None]] = {}
    for key, (_, row) in selected.items():
        snapshots[key] = {
            name: _as_float(row[index]) if index < len(row) else None
            for name in wanted
            if (index := indexes.get(name)) is not None
        }
    return snapshots


def _pct(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:+.{digits}%}"


def _plain_pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}%}"


def _price(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if 0 < abs(value) < 1:
        return f"{value:,.4f}"
    return f"{value:,.{digits}f}"


def _market_tone(
    macro: dict[str, float | None],
    sentiment: dict[str, float | None],
) -> tuple[str, tuple[str, ...]]:
    score = 0
    details: list[str] = []
    vix = macro.get("vix")
    if vix is not None:
        if vix >= 25:
            score -= 1
            details.append(f"VIX {vix:.1f} (elevated)")
        elif vix <= 18:
            score += 1
            details.append(f"VIX {vix:.1f} (calm)")
        else:
            details.append(f"VIX {vix:.1f}")
    dxy_change = macro.get("dxy_change_5d")
    if dxy_change is not None:
        if dxy_change >= 0.005:
            score -= 1
            details.append(f"DXY 5d {_pct(dxy_change)} (dollar firm)")
        elif dxy_change <= -0.005:
            score += 1
            details.append(f"DXY 5d {_pct(dxy_change)} (dollar softer)")
        else:
            details.append(f"DXY 5d {_pct(dxy_change)}")
    spx = macro.get("spx_ret_5d")
    if spx is not None:
        if spx >= 0.01:
            score += 1
            details.append(f"SPX 5d {_pct(spx)}")
        elif spx <= -0.01:
            score -= 1
            details.append(f"SPX 5d {_pct(spx)}")
        else:
            details.append(f"SPX 5d {_pct(spx)}")
    fear_greed = sentiment.get("fear_greed")
    if fear_greed is not None:
        if fear_greed >= 60:
            score += 1
            details.append(f"Fear & Greed {fear_greed:.0f} (greed)")
        elif fear_greed <= 40:
            score -= 1
            details.append(f"Fear & Greed {fear_greed:.0f} (fear)")
        else:
            details.append(f"Fear & Greed {fear_greed:.0f}")
    if score >= 2:
        return "risk-on", tuple(details)
    if score <= -2:
        return "risk-off", tuple(details)
    return "mixed", tuple(details)


def _trend_for(side: str, value: float | None) -> str | None:
    if value is None:
        return None
    if side == "long":
        return "positive" if value > 0 else "negative"
    return "negative" if value > 0 else "positive"


def _trade_thesis(
    recommendation: Recommendation,
    decision: DecisionLogEntry,
    snapshots: dict[tuple[str, str], dict[str, float | None]],
    *,
    tone: str,
    tone_details: tuple[str, ...],
    ma_snapshot: MovingAverageSnapshot | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    snapshot = snapshots.get((recommendation.symbol, recommendation.resolution))
    if snapshot is None:
        snapshot = snapshots.get((recommendation.symbol, "1d"), {})
    support: list[str] = [
        f"Model: {recommendation.resolution} blend expects "
        f"{recommendation.expected_return:+.2%} over the horizon with "
        f"P(up)={recommendation.probability_up:.1%}."
    ]
    cautions: list[str] = []
    ret_7d = snapshot.get("ret_7d")
    trend = snapshot.get("ema_trend_20_50")
    momentum_supports = ret_7d is not None and (
        (recommendation.side == "long" and ret_7d > 0)
        or (recommendation.side == "short" and ret_7d < 0)
    )
    trend_supports = trend is not None and (
        (recommendation.side == "long" and trend > 0)
        or (recommendation.side == "short" and trend < 0)
    )
    if ret_7d is not None or trend is not None:
        trend_text = _trend_for(recommendation.side, trend)
        line = (
            "Trend/momentum: "
            f"7d return {_pct(ret_7d)}"
            + (f"; EMA 20/50 trend {trend_text}" if trend_text else "")
            + "."
        )
        if momentum_supports or trend_supports:
            support.append(line)
        if (ret_7d is not None and not momentum_supports) or (
            trend is not None and not trend_supports
        ):
            cautions.append("Trend/momentum is not aligned with this trade direction.")
    if (
        ma_snapshot is not None
        and ma_snapshot.sma_200 is not None
        and ma_snapshot.price_vs_sma_200 is not None
        and ma_snapshot.sma_trend_50_200 is not None
    ):
        cross = f" ({ma_snapshot.cross})" if ma_snapshot.cross else ""
        ma_line = (
            "Long-term trend: "
            f"price {_pct(ma_snapshot.price_vs_sma_50)} vs SMA50, "
            f"{_pct(ma_snapshot.price_vs_sma_200)} vs SMA200; "
            f"SMA50/SMA200 {_pct(ma_snapshot.sma_trend_50_200)}{cross}."
        )
        long_term_supports = (
            recommendation.side == "long"
            and ma_snapshot.price_vs_sma_200 > 0
            and ma_snapshot.sma_trend_50_200 > 0
        ) or (
            recommendation.side == "short"
            and ma_snapshot.price_vs_sma_200 < 0
            and ma_snapshot.sma_trend_50_200 < 0
        )
        if long_term_supports:
            support.append(ma_line)
        else:
            cautions.append(
                f"{ma_line} Long-term trend is not aligned with this trade direction."
            )
        short_term_conflict = (
            recommendation.side == "long"
            and ma_snapshot.price_vs_sma_50 is not None
            and ma_snapshot.price_vs_sma_50 < 0
        ) or (
            recommendation.side == "short"
            and ma_snapshot.price_vs_sma_50 is not None
            and ma_snapshot.price_vs_sma_50 > 0
        )
        if short_term_conflict:
            cautions.append("Price is on the wrong side of SMA50 for this trade direction.")
    funding = snapshot.get("funding_rate")
    oi_change = snapshot.get("oi_change_3d")
    if funding is not None or oi_change is not None:
        support.append(f"Positioning: funding {_pct(funding, 4)}; OI 3d change {_pct(oi_change)}.")
    adverse_macro = (recommendation.side == "long" and tone == "risk-off") or (
        recommendation.side == "short" and tone == "risk-on"
    )
    macro_line = (
        f"Macro/sentiment backdrop: {tone}"
        + (f" ({'; '.join(tone_details)})" if tone_details else "")
        + "."
    )
    if not adverse_macro:
        support.append(macro_line)
    funding_z = snapshot.get("funding_z_30d")
    if recommendation.side == "long" and funding_z is not None and funding_z >= 2:
        cautions.append("Funding is crowded long; long entries are more vulnerable.")
    if recommendation.side == "short" and funding_z is not None and funding_z <= -2:
        cautions.append("Funding is crowded short; short entries are more vulnerable.")
    atr = snapshot.get("atr_pct_14")
    if atr is not None and atr >= 0.06:
        cautions.append(f"ATR is high at {atr:.2%}; use smaller size or wait for calmer bars.")
    if recommendation.side == "long" and tone == "risk-off":
        cautions.append("Macro tone is risk-off, which can pressure long crypto exposure.")
    if recommendation.side == "short" and tone == "risk-on":
        cautions.append("Macro tone is risk-on, which can squeeze short crypto exposure.")
    if decision.atr_pct is None:
        cautions.append("ATR was unavailable when sizing this signal.")
    return tuple(support), tuple(cautions)


def _near_miss_reason(
    decision: DecisionLogEntry,
    risk: RiskConfig,
) -> str:
    if decision.reason != "threshold not met":
        return decision.reason
    reasons: list[str] = []
    if abs(decision.expected_return) < risk.min_expected_return:
        reasons.append("expected return below threshold")
    if (
        decision.expected_return >= risk.min_expected_return
        and decision.probability_up < risk.min_probability
    ):
        reasons.append("long probability below threshold")
    if (
        decision.expected_return <= -risk.min_expected_return
        and decision.probability_up > 1 - risk.min_probability
    ):
        reasons.append("short probability below threshold")
    if decision.atr_pct is None:
        reasons.append("ATR unavailable")
    return "; ".join(reasons) or decision.reason


def _score(decision: DecisionLogEntry) -> float:
    conviction = abs(decision.probability_up - 0.5) * 2
    return abs(decision.expected_return) * (0.5 + conviction)


def _news_tags(item: NewsItem) -> tuple[str, ...]:
    text = f"{item.title} {item.summary or ''}".upper()
    tags = [
        symbol
        for symbol, keywords in COIN_KEYWORDS.items()
        if any(re.search(rf"\b{re.escape(keyword)}\b", text) for keyword in keywords)
    ]
    if any(re.search(rf"\b{re.escape(keyword)}\b", text) for keyword in MACRO_KEYWORDS):
        tags.append("macro")
    return tuple(tags)


def build_market_brief(
    storage: Storage,
    universe: UniverseConfig,
    risk: RiskConfig,
    *,
    now: datetime | None = None,
    news_limit: int = 5,
) -> MarketBrief:
    generated_at = now or utc_now()
    decisions = storage.read_decision_log()
    if not decisions:
        raise ValueError("no decision log found; run `quant-desk nightly` first")
    decision_ts = max(item.decision_ts for item in decisions)
    latest = [item for item in decisions if item.decision_ts == decision_ts]
    recommendations = [
        item for item in storage.read_paper_recommendations() if item.decision_ts == decision_ts
    ]
    recommendations_by_symbol = {item.symbol: item for item in recommendations}
    missing = [
        decision
        for decision in latest
        if decision.tradeable and decision.symbol not in recommendations_by_symbol
    ]
    preview_by_symbol: dict[str, Recommendation] = {}
    if missing:
        closes = storage.latest_closes(universe.symbol_names, universe.timeframes)
        previews = build_recommendations(
            [
                AggregateSignal(
                    symbol=decision.symbol,
                    expected_return=decision.expected_return,
                    probability_up=decision.probability_up,
                    atr_pct=decision.atr_pct,
                    decision_ts=decision.decision_ts,
                    resolutions=tuple(decision.resolutions),
                )
                for decision in missing
            ],
            closes,
            risk,
        )
        preview_by_symbol = {item.symbol: item for item in previews}
    columns, rows = storage.read_training_dataset(
        symbols=universe.symbol_names,
        resolutions=universe.timeframes,
        horizons=[7],
    )
    snapshots = _feature_snapshots(columns, rows, as_of=decision_ts)
    macro_snapshot = next(
        (snapshot for (symbol, resolution), snapshot in snapshots.items() if resolution == "1d"),
        {},
    )
    tone, tone_details = _market_tone(macro_snapshot, macro_snapshot)
    warnings: list[str] = []
    trends: list[MovingAverageSnapshot] = []
    trend_by_symbol: dict[str, MovingAverageSnapshot] = {}
    for symbol in dict.fromkeys(decision.symbol for decision in latest):
        trend = moving_average_snapshot(
            storage.read_candles(symbol, "1d"),
            symbol=symbol,
            as_of=decision_ts,
        )
        if trend is None:
            warnings.append(f"{symbol} has no closed 1d candles for SMA context")
            continue
        trends.append(trend)
        trend_by_symbol[symbol] = trend
    actionable: list[BriefTrade] = []
    for decision in latest:
        if not decision.tradeable:
            continue
        recommendation = recommendations_by_symbol.get(decision.symbol)
        preview = False
        if recommendation is None:
            recommendation = preview_by_symbol.get(decision.symbol)
            preview = recommendation is not None
        if recommendation is None:
            warnings.append(
                f"{decision.symbol} was tradeable but has no saved paper recommendation"
            )
            continue
        support, cautions = _trade_thesis(
            recommendation,
            decision,
            snapshots,
            tone=tone,
            tone_details=tone_details,
            ma_snapshot=trend_by_symbol.get(decision.symbol),
        )
        actionable.append(
            BriefTrade(
                recommendation=recommendation,
                decision=decision,
                support=support,
                cautions=cautions,
                preview=preview,
            )
        )
    near_misses = tuple(
        NearMiss(decision=item, reason=_near_miss_reason(item, risk))
        for item in sorted(
            (item for item in latest if not item.tradeable),
            key=_score,
            reverse=True,
        )[:4]
    )
    long_count = sum(
        1
        for item in latest
        if item.expected_return >= risk.min_expected_return
        and item.probability_up >= risk.min_probability
    )
    short_count = sum(
        1
        for item in latest
        if item.expected_return <= -risk.min_expected_return
        and item.probability_up <= 1 - risk.min_probability
    )
    average_expected = statistics.fmean(item.expected_return for item in latest)
    runs = storage.read_nightly_runs(limit=1)
    if runs and runs[0].status != "ok":
        warnings.append(f"last nightly run finished with status: {runs[0].status}")
    snapshot_age = generated_at - decision_ts
    if snapshot_age > timedelta(hours=12):
        warnings.append(
            f"decision snapshot is {snapshot_age.total_seconds() / 3600:.1f}h old; "
            "prices may have moved and the entry levels may no longer be valid"
        )
    readiness = check_nightly_readiness(
        storage,
        universe,
        as_of=generated_at,
        run_quality=False,
    )
    warnings.extend(readiness.errors)
    warnings.extend(f"readiness: {warning}" for warning in readiness.warnings)
    if readiness.errors:
        warnings.insert(0, "data readiness is BLOCKED; treat this brief as stale")
    news = tuple(
        TaggedNews(item=item, tags=_news_tags(item))
        for item in storage.read_latest_news(limit=news_limit)
    )
    return MarketBrief(
        generated_at=generated_at,
        decision_ts=decision_ts,
        last_run=runs[0] if runs else None,
        readiness=readiness,
        long_count=long_count,
        short_count=short_count,
        neutral_count=len(latest) - long_count - short_count,
        average_expected=average_expected,
        tone=tone,
        tone_details=tone_details,
        actionable=tuple(actionable),
        near_misses=near_misses,
        trends=tuple(sorted(trends, key=lambda item: item.symbol)),
        news=news,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def format_market_brief(
    brief: MarketBrief,
    *,
    timezone: str = "Asia/Kolkata",
) -> str:
    local = ZoneInfo(timezone)
    generated = brief.generated_at.astimezone(local)
    lines = [
        f"Quant Desk Brief — {generated:%Y-%m-%d %H:%M} {local.tzname(generated)}",
    ]
    if brief.decision_ts is not None:
        lines.append(f"Decision snapshot: {brief.decision_ts:%Y-%m-%d %H:%M} UTC")
    if brief.last_run is not None:
        lines.append(
            f"Last nightly: {brief.last_run.status} "
            f"({brief.last_run.started_at:%Y-%m-%d %H:%M} UTC)"
        )
    status = "OK" if brief.readiness.ready else "BLOCKED"
    lines.append(f"Data readiness: {status}")
    lines.append(
        f"Market: {brief.tone} | {brief.long_count} long / "
        f"{brief.short_count} short / {brief.neutral_count} neutral | "
        f"avg expected {brief.average_expected:+.2%}"
    )
    if brief.tone_details:
        lines.append("Macro: " + " | ".join(brief.tone_details))
    if brief.trends:
        lines.append("")
        lines.append("TREND (1d SMA50/200)")
        for trend in brief.trends:
            cross = f" ({trend.cross})" if trend.cross else ""
            lines.append(
                f"  {trend.symbol:10} close {_price(trend.price)} "
                f"({trend.bar_ts:%Y-%m-%d}) | "
                f"SMA50 {_price(trend.sma_50)} ({_pct(trend.price_vs_sma_50)}) | "
                f"SMA200 {_price(trend.sma_200)} ({_pct(trend.price_vs_sma_200)}) | "
                f"SMA50/SMA200 {_pct(trend.sma_trend_50_200)}{cross}"
            )
    lines.append(f"Verdict: {brief.verdict}")
    lines.append("")
    lines.append("ACTIONABLE")
    if not brief.actionable:
        lines.append("  No actionable trades.")
    for index, trade in enumerate(brief.actionable, start=1):
        item = trade.recommendation
        lines.append(
            f"  {index}. {item.symbol} {item.side.upper()} {item.resolution} | "
            f"entry {item.entry:.2f} | stop {item.stop:.2f} | target {item.target:.2f}"
        )
        lines.append(
            f"     Size {item.notional:.2f} ({item.weight:.2%} capital) | "
            f"stop {item.stop_pct:.2%} | target {item.target_pct:.2%} | "
            f"expected {item.expected_return:+.2%} | P(up) {item.probability_up:.1%}"
        )
        if trade.preview:
            lines.append(
                "     Preview only: this run did not save a paper recommendation."
            )
        for point in trade.support:
            lines.append(f"     - {point}")
        if trade.cautions:
            lines.append("     Cautions:")
            for point in trade.cautions:
                lines.append(f"     - {point}")
    lines.append("")
    lines.append("NEAR MISSES")
    if not brief.near_misses:
        lines.append("  None.")
    for trade in brief.near_misses:
        item = trade.decision
        lines.append(
            f"  {item.symbol}: expected {item.expected_return:+.2%} | "
            f"P(up) {item.probability_up:.1%} — {trade.reason}"
        )
    if brief.news:
        lines.append("")
        lines.append("CRYPTO / FINANCE NEWS (context only, not model inputs)")
        for tagged in brief.news:
            source = tagged.item.source
            title = tagged.item.title
            if tagged.tags:
                title = f"{title} [{' '.join(tagged.tags)}]"
            lines.append(f"  - [{source}] {title}")
    if brief.warnings:
        lines.append("")
        lines.append("WARNINGS")
        for warning in brief.warnings:
            lines.append(f"  - {warning}")
    lines.append("")
    lines.append("Recommendation only. No orders were placed.")
    return "\n".join(lines)
