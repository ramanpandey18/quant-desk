from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from quant_desk.constants import (
    DEFAULT_PAPER_FEE_BPS,
    DEFAULT_PAPER_SLIPPAGE_BPS,
    SOURCE,
    VENUE,
)


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def float_or_none(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def int_or_none(value: object) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


@dataclass(frozen=True, slots=True)
class IngestResult:
    dataset: str
    symbol: str | None
    resolution: str | None
    rows: int
    status: str
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Candle:
    symbol: str
    resolution: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    venue: str = VENUE
    source: str = SOURCE
    ingested_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.venue,
            self.symbol,
            self.resolution,
            self.ts,
            self.open,
            self.high,
            self.low,
            self.close,
            self.volume,
            self.source,
            self.ingested_at,
        )


@dataclass(frozen=True, slots=True)
class Instrument:
    symbol: str
    product_id: int | None
    description: str | None
    contract_type: str | None
    underlying_asset: str | None
    quoting_asset: str | None
    contract_value: float | None
    tick_size: float | None
    taker_fee: float | None
    maker_fee: float | None
    funding_interval_seconds: int | None
    max_leverage_notional: float | None
    launch_time: datetime | None
    state: str | None
    trading_status: str | None
    raw: str
    venue: str = VENUE
    updated_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.venue,
            self.symbol,
            self.product_id,
            self.description,
            self.contract_type,
            self.underlying_asset,
            self.quoting_asset,
            self.contract_value,
            self.tick_size,
            self.taker_fee,
            self.maker_fee,
            self.funding_interval_seconds,
            self.max_leverage_notional,
            self.launch_time,
            self.state,
            self.trading_status,
            self.raw,
            self.updated_at,
        )


@dataclass(frozen=True, slots=True)
class TickerSnapshot:
    symbol: str
    observed_at: datetime
    mark_price: float | None
    spot_price: float | None
    funding_rate: float | None
    oi_contracts: float | None
    oi_value_usd: float | None
    turnover_usd: float | None
    best_bid: float | None
    best_ask: float | None
    raw: str
    venue: str = VENUE

    def as_row(self) -> tuple[object, ...]:
        return (
            self.venue,
            self.symbol,
            self.observed_at,
            self.mark_price,
            self.spot_price,
            self.funding_rate,
            self.oi_contracts,
            self.oi_value_usd,
            self.turnover_usd,
            self.best_bid,
            self.best_ask,
            self.raw,
        )


@dataclass(frozen=True, slots=True)
class FundingRate:
    symbol: str
    resolution: str
    ts: datetime
    funding_rate: float
    venue: str = VENUE
    source: str = SOURCE
    ingested_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.venue,
            self.symbol,
            self.resolution,
            self.ts,
            self.funding_rate,
            self.source,
            self.ingested_at,
        )


@dataclass(frozen=True, slots=True)
class OpenInterest:
    symbol: str
    resolution: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    venue: str = VENUE
    source: str = SOURCE
    ingested_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.venue,
            self.symbol,
            self.resolution,
            self.ts,
            self.open,
            self.high,
            self.low,
            self.close,
            self.source,
            self.ingested_at,
        )


@dataclass(frozen=True, slots=True)
class FeatureValue:
    symbol: str
    resolution: str
    ts: datetime
    feature: str
    value: float
    venue: str = VENUE
    computed_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.venue,
            self.symbol,
            self.resolution,
            self.ts,
            self.feature,
            self.value,
            self.computed_at,
        )


@dataclass(frozen=True, slots=True)
class LabelValue:
    symbol: str
    resolution: str
    ts: datetime
    horizon_days: int
    forward_return: float
    venue: str = VENUE
    computed_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.venue,
            self.symbol,
            self.resolution,
            self.ts,
            self.horizon_days,
            self.forward_return,
            self.computed_at,
        )


@dataclass(frozen=True, slots=True)
class ContextPoint:
    series_id: str
    category: str
    observation_date: date
    value: float
    source: str
    metadata: str | None = None
    fetched_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.series_id,
            self.category,
            self.observation_date,
            self.value,
            self.source,
            self.metadata,
            self.fetched_at,
        )


@dataclass(frozen=True, slots=True)
class NewsItem:
    item_id: str
    source: str
    title: str
    link: str
    published_at: datetime | None
    summary: str | None
    fetched_at: datetime = field(default_factory=utc_now)

    def as_row(self) -> tuple[object, ...]:
        return (
            self.item_id,
            self.source,
            self.title,
            self.link,
            self.published_at,
            self.summary,
            self.fetched_at,
        )


@dataclass(frozen=True, slots=True)
class WatchlistEntry:
    symbol: str
    asset: str
    status: str
    source: str
    notes: str | None
    added_at: datetime


@dataclass(frozen=True, slots=True)
class PaperRecommendation:
    decision_ts: datetime
    symbol: str
    side: str
    resolution: str
    horizon_days: int
    entry: float
    stop: float
    target: float
    stop_pct: float
    target_pct: float
    notional: float
    weight: float
    expected_return: float
    probability_up: float
    created_at: datetime
    exit_ts: datetime | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    gross_return: float | None = None
    realized_return: float | None = None
    r_multiple: float | None = None
    fee_bps: float = DEFAULT_PAPER_FEE_BPS
    slippage_bps: float = DEFAULT_PAPER_SLIPPAGE_BPS
    taken: bool | None = None
    decided_at: datetime | None = None
    notes: str | None = None
    skip_reason: str | None = None

    @property
    def decision_status(self) -> str:
        if self.taken is True:
            return "taken"
        if self.taken is False:
            return "skipped"
        return "proposed"


@dataclass(frozen=True, slots=True)
class DecisionLogEntry:
    decision_ts: datetime
    symbol: str
    expected_return: float
    probability_up: float
    atr_pct: float | None
    resolutions: tuple[str, ...]
    tradeable: bool
    side: str | None
    resolution: str | None
    reason: str
    recorded_at: datetime


@dataclass(frozen=True, slots=True)
class NightlyRun:
    run_id: str
    started_at: datetime
    finished_at: datetime | None
    status: str
    refresh_start: datetime | None
    refresh_end: datetime | None
    signals: int
    recommendations: int
    saved: int
    paper_evaluated: int
    paper_skipped: int
    warnings: tuple[str, ...]
    error: str | None


@dataclass(frozen=True, slots=True)
class QualityIssue:
    symbol: str
    resolution: str
    issue_type: str
    severity: str
    details: str
    ts: datetime | None = None
