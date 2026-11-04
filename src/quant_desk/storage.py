from __future__ import annotations

import csv
import json
import logging
import tempfile
import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from quant_desk.constants import (
    DEFAULT_PAPER_FEE_BPS,
    DEFAULT_PAPER_SLIPPAGE_BPS,
    VENUE,
)
from quant_desk.models import (
    Candle,
    ContextPoint,
    DecisionLogEntry,
    FeatureValue,
    FundingRate,
    Instrument,
    LabelValue,
    NewsItem,
    NightlyRun,
    OpenInterest,
    PaperRecommendation,
    QualityIssue,
    TickerSnapshot,
    WatchlistEntry,
    utc_now,
)
from quant_desk.portfolio import Recommendation

logger = logging.getLogger(__name__)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS instruments (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    product_id BIGINT,
    description VARCHAR,
    contract_type VARCHAR,
    underlying_asset VARCHAR,
    quoting_asset VARCHAR,
    contract_value DOUBLE,
    tick_size DOUBLE,
    taker_fee DOUBLE,
    maker_fee DOUBLE,
    funding_interval_seconds BIGINT,
    max_leverage_notional DOUBLE,
    launch_time TIMESTAMP,
    state VARCHAR,
    trading_status VARCHAR,
    raw VARCHAR,
    updated_at TIMESTAMP NOT NULL,
    PRIMARY KEY (venue, symbol)
);

CREATE TABLE IF NOT EXISTS candles (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    volume DOUBLE NOT NULL,
    source VARCHAR NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    PRIMARY KEY (venue, symbol, resolution, ts)
);

CREATE TABLE IF NOT EXISTS funding_rates (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,
    funding_rate DOUBLE NOT NULL,
    source VARCHAR NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    PRIMARY KEY (venue, symbol, resolution, ts)
);

CREATE TABLE IF NOT EXISTS open_interest (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    source VARCHAR NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    PRIMARY KEY (venue, symbol, resolution, ts)
);

CREATE TABLE IF NOT EXISTS feature_values (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,
    feature VARCHAR NOT NULL,
    value DOUBLE NOT NULL,
    computed_at TIMESTAMP NOT NULL,
    PRIMARY KEY (venue, symbol, resolution, ts, feature)
);

CREATE TABLE IF NOT EXISTS labels (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,
    horizon_days INTEGER NOT NULL,
    forward_return DOUBLE NOT NULL,
    computed_at TIMESTAMP NOT NULL,
    PRIMARY KEY (venue, symbol, resolution, ts, horizon_days)
);

CREATE TABLE IF NOT EXISTS ticker_snapshots (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    observed_at TIMESTAMP NOT NULL,
    mark_price DOUBLE,
    spot_price DOUBLE,
    funding_rate DOUBLE,
    oi_contracts DOUBLE,
    oi_value_usd DOUBLE,
    turnover_usd DOUBLE,
    best_bid DOUBLE,
    best_ask DOUBLE,
    raw VARCHAR,
    PRIMARY KEY (venue, symbol, observed_at)
);

CREATE TABLE IF NOT EXISTS context_series (
    series_id VARCHAR NOT NULL,
    category VARCHAR NOT NULL,
    observation_date DATE NOT NULL,
    value DOUBLE NOT NULL,
    source VARCHAR NOT NULL,
    metadata VARCHAR,
    fetched_at TIMESTAMP NOT NULL,
    PRIMARY KEY (series_id, observation_date)
);

CREATE TABLE IF NOT EXISTS news_items (
    item_id VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    title VARCHAR NOT NULL,
    link VARCHAR NOT NULL,
    published_at TIMESTAMP,
    summary VARCHAR,
    fetched_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id VARCHAR PRIMARY KEY,
    dataset VARCHAR NOT NULL,
    symbol VARCHAR,
    resolution VARCHAR,
    start_ts TIMESTAMP,
    end_ts TIMESTAMP,
    rows_written BIGINT NOT NULL DEFAULT 0,
    status VARCHAR NOT NULL,
    error VARCHAR,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS quality_issues (
    issue_id VARCHAR PRIMARY KEY,
    run_id VARCHAR,
    symbol VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    issue_type VARCHAR NOT NULL,
    severity VARCHAR NOT NULL,
    details VARCHAR NOT NULL,
    ts TIMESTAMP,
    detected_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS watchlist (
    symbol VARCHAR PRIMARY KEY,
    asset VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    notes VARCHAR,
    added_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_recommendations (
    decision_ts TIMESTAMP NOT NULL,
    symbol VARCHAR NOT NULL,
    side VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    horizon_days INTEGER NOT NULL,
    entry DOUBLE NOT NULL,
    stop DOUBLE NOT NULL,
    target DOUBLE NOT NULL,
    stop_pct DOUBLE NOT NULL,
    target_pct DOUBLE NOT NULL,
    notional DOUBLE NOT NULL,
    weight DOUBLE NOT NULL,
    expected_return DOUBLE NOT NULL,
    probability_up DOUBLE NOT NULL,
    created_at TIMESTAMP NOT NULL,
    exit_ts TIMESTAMP,
    exit_price DOUBLE,
    exit_reason VARCHAR,
    gross_return DOUBLE,
    realized_return DOUBLE,
    r_multiple DOUBLE,
    fee_bps DOUBLE NOT NULL DEFAULT 5.0,
    slippage_bps DOUBLE NOT NULL DEFAULT 3.0,
    taken BOOLEAN,
    decided_at TIMESTAMP,
    notes VARCHAR,
    skip_reason VARCHAR,
    PRIMARY KEY (decision_ts, symbol, resolution)
);

CREATE TABLE IF NOT EXISTS decision_log (
    decision_ts TIMESTAMP NOT NULL,
    symbol VARCHAR NOT NULL,
    expected_return DOUBLE NOT NULL,
    probability_up DOUBLE NOT NULL,
    atr_pct DOUBLE,
    resolutions VARCHAR NOT NULL,
    tradeable BOOLEAN NOT NULL,
    side VARCHAR,
    resolution VARCHAR,
    reason VARCHAR NOT NULL,
    recorded_at TIMESTAMP NOT NULL,
    PRIMARY KEY (decision_ts, symbol)
);

CREATE TABLE IF NOT EXISTS nightly_runs (
    run_id VARCHAR PRIMARY KEY,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    status VARCHAR NOT NULL,
    refresh_start TIMESTAMP,
    refresh_end TIMESTAMP,
    signals INTEGER NOT NULL DEFAULT 0,
    recommendations INTEGER NOT NULL DEFAULT 0,
    saved INTEGER NOT NULL DEFAULT 0,
    paper_evaluated INTEGER NOT NULL DEFAULT 0,
    paper_skipped INTEGER NOT NULL DEFAULT 0,
    warnings VARCHAR,
    error VARCHAR
);
"""


class Storage:
    def __init__(self, path: Path | str, *, read_only: bool = False) -> None:
        self.path = str(path)
        self.read_only = read_only and self.path != ":memory:"
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(self.path, read_only=self.read_only)
        self._con.execute("SET TimeZone='UTC'")
        if not self.read_only:
            self._con.execute(SCHEMA_SQL)
            self._migrate_schema()

    def _migrate_schema(self) -> None:
        self._con.execute(
            "ALTER TABLE paper_recommendations ADD COLUMN IF NOT EXISTS gross_return DOUBLE"
        )
        self._con.execute(
            "ALTER TABLE paper_recommendations "
            f"ADD COLUMN IF NOT EXISTS fee_bps DOUBLE DEFAULT {DEFAULT_PAPER_FEE_BPS}"
        )
        self._con.execute(
            "ALTER TABLE paper_recommendations "
            f"ADD COLUMN IF NOT EXISTS slippage_bps DOUBLE DEFAULT {DEFAULT_PAPER_SLIPPAGE_BPS}"
        )
        self._con.execute(
            "UPDATE paper_recommendations SET fee_bps = ? WHERE fee_bps IS NULL",
            [DEFAULT_PAPER_FEE_BPS],
        )
        self._con.execute(
            "UPDATE paper_recommendations SET slippage_bps = ? WHERE slippage_bps IS NULL",
            [DEFAULT_PAPER_SLIPPAGE_BPS],
        )
        self._con.execute(
            "ALTER TABLE paper_recommendations ADD COLUMN IF NOT EXISTS taken BOOLEAN"
        )
        self._con.execute(
            "ALTER TABLE paper_recommendations ADD COLUMN IF NOT EXISTS decided_at TIMESTAMP"
        )
        self._con.execute(
            "ALTER TABLE paper_recommendations ADD COLUMN IF NOT EXISTS notes VARCHAR"
        )
        self._con.execute(
            "ALTER TABLE paper_recommendations ADD COLUMN IF NOT EXISTS skip_reason VARCHAR"
        )

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def upsert_candles(self, candles: Sequence[Candle]) -> int:
        if not candles:
            return 0
        self._con.executemany(
            "INSERT OR REPLACE INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [candle.as_row() for candle in candles],
        )
        return len(candles)

    def upsert_funding_rates(self, rates: Sequence[FundingRate]) -> int:
        if not rates:
            return 0
        self._con.executemany(
            "INSERT OR REPLACE INTO funding_rates VALUES (?, ?, ?, ?, ?, ?, ?)",
            [rate.as_row() for rate in rates],
        )
        return len(rates)

    def upsert_open_interest(self, points: Sequence[OpenInterest]) -> int:
        if not points:
            return 0
        self._con.executemany(
            "INSERT OR REPLACE INTO open_interest VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [point.as_row() for point in points],
        )
        return len(points)

    def _bulk_upsert_rows(
        self,
        table: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[object]],
    ) -> int:
        if not rows:
            return 0
        column_sql = ", ".join(columns)
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            suffix=".csv",
            delete=False,
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
            temp_path = Path(handle.name)
        try:
            self._con.execute(
                f"INSERT OR REPLACE INTO {table} ({column_sql}) "
                f"SELECT {column_sql} FROM read_csv_auto(?, header=true)",
                [str(temp_path)],
            )
        finally:
            temp_path.unlink(missing_ok=True)
        return len(rows)

    def upsert_features(self, features: Sequence[FeatureValue]) -> int:
        return self._bulk_upsert_rows(
            "feature_values",
            ("venue", "symbol", "resolution", "ts", "feature", "value", "computed_at"),
            [feature.as_row() for feature in features],
        )

    def upsert_labels(self, labels: Sequence[LabelValue]) -> int:
        return self._bulk_upsert_rows(
            "labels",
            (
                "venue",
                "symbol",
                "resolution",
                "ts",
                "horizon_days",
                "forward_return",
                "computed_at",
            ),
            [label.as_row() for label in labels],
        )

    def upsert_instruments(self, instruments: Sequence[Instrument]) -> int:
        if not instruments:
            return 0
        self._con.executemany(
            "INSERT OR REPLACE INTO instruments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [instrument.as_row() for instrument in instruments],
        )
        return len(instruments)

    def insert_ticker_snapshots(self, snapshots: Sequence[TickerSnapshot]) -> int:
        if not snapshots:
            return 0
        self._con.executemany(
            "INSERT OR REPLACE INTO ticker_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [snapshot.as_row() for snapshot in snapshots],
        )
        return len(snapshots)

    def upsert_context_points(self, points: Sequence[ContextPoint]) -> int:
        if not points:
            return 0
        self._con.executemany(
            "INSERT OR REPLACE INTO context_series VALUES (?, ?, ?, ?, ?, ?, ?)",
            [point.as_row() for point in points],
        )
        return len(points)

    def upsert_news_items(self, items: Sequence[NewsItem]) -> int:
        if not items:
            return 0
        self._con.executemany(
            "INSERT OR REPLACE INTO news_items VALUES (?, ?, ?, ?, ?, ?, ?)",
            [item.as_row() for item in items],
        )
        return len(items)

    def start_ingest_run(
        self,
        *,
        dataset: str,
        symbol: str | None,
        resolution: str | None,
        start_ts: datetime | None,
        end_ts: datetime | None,
    ) -> str:
        run_id = uuid.uuid4().hex
        self._con.execute(
            """
            INSERT INTO ingest_runs
                (run_id, dataset, symbol, resolution, start_ts, end_ts, rows_written,
                 status, error, started_at, finished_at)
            VALUES (?, ?, ?, ?, ?, ?, 0, 'running', NULL, ?, NULL)
            """,
            [run_id, dataset, symbol, resolution, start_ts, end_ts, utc_now()],
        )
        return run_id

    def finish_ingest_run(
        self,
        run_id: str,
        *,
        rows_written: int,
        status: str,
        error: str | None = None,
    ) -> None:
        self._con.execute(
            """
            UPDATE ingest_runs
            SET rows_written = ?, status = ?, error = ?, finished_at = ?
            WHERE run_id = ?
            """,
            [rows_written, status, error, utc_now(), run_id],
        )

    def coverage(self) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT venue, symbol, resolution, COUNT(*) AS rows,
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM candles
            GROUP BY venue, symbol, resolution
            ORDER BY venue, symbol, resolution
            """
        ).fetchall()
        return [
            {
                "venue": row[0],
                "symbol": row[1],
                "resolution": row[2],
                "rows": row[3],
                "first_ts": _as_utc(row[4]),
                "last_ts": _as_utc(row[5]),
            }
            for row in rows
        ]

    def funding_coverage(self) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT venue, symbol, resolution, COUNT(*) AS rows,
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM funding_rates
            GROUP BY venue, symbol, resolution
            ORDER BY venue, symbol, resolution
            """
        ).fetchall()
        return [self._coverage_row(row) for row in rows]

    def open_interest_coverage(self) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT venue, symbol, resolution, COUNT(*) AS rows,
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM open_interest
            GROUP BY venue, symbol, resolution
            ORDER BY venue, symbol, resolution
            """
        ).fetchall()
        return [self._coverage_row(row) for row in rows]

    @staticmethod
    def _coverage_row(row: Sequence[Any]) -> dict[str, Any]:
        return {
            "venue": row[0],
            "symbol": row[1],
            "resolution": row[2],
            "rows": row[3],
            "first_ts": _as_utc(row[4]),
            "last_ts": _as_utc(row[5]),
        }

    def feature_coverage(self) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT venue, symbol, resolution, COUNT(*) AS rows,
                   COUNT(DISTINCT feature) AS features,
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM feature_values
            GROUP BY venue, symbol, resolution
            ORDER BY venue, symbol, resolution
            """
        ).fetchall()
        return [
            {
                "venue": row[0],
                "symbol": row[1],
                "resolution": row[2],
                "rows": row[3],
                "features": row[4],
                "first_ts": _as_utc(row[5]),
                "last_ts": _as_utc(row[6]),
            }
            for row in rows
        ]

    def label_coverage(self) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT venue, symbol, resolution, horizon_days, COUNT(*) AS rows,
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM labels
            GROUP BY venue, symbol, resolution, horizon_days
            ORDER BY venue, symbol, resolution, horizon_days
            """
        ).fetchall()
        return [
            {
                "venue": row[0],
                "symbol": row[1],
                "resolution": row[2],
                "horizon_days": row[3],
                "rows": row[4],
                "first_ts": _as_utc(row[5]),
                "last_ts": _as_utc(row[6]),
            }
            for row in rows
        ]

    def read_features(
        self,
        symbol: str,
        resolution: str,
        *,
        feature: str | None = None,
        venue: str | None = None,
    ) -> list[FeatureValue]:
        query = """
            SELECT venue, symbol, resolution, ts, feature, value, computed_at
            FROM feature_values
            WHERE symbol = ? AND resolution = ?
        """
        params: list[object] = [symbol, resolution]
        if feature is not None:
            query += " AND feature = ?"
            params.append(feature)
        if venue is not None:
            query += " AND venue = ?"
            params.append(venue)
        query += " ORDER BY ts, feature"
        rows = self._con.execute(query, params).fetchall()
        return [
            FeatureValue(
                venue=row[0],
                symbol=row[1],
                resolution=row[2],
                ts=_as_utc(row[3]),
                feature=row[4],
                value=row[5],
                computed_at=_as_utc(row[6]),
            )
            for row in rows
        ]

    def read_labels(
        self,
        symbol: str,
        resolution: str,
        *,
        venue: str | None = None,
    ) -> list[LabelValue]:
        query = """
            SELECT venue, symbol, resolution, ts, horizon_days, forward_return, computed_at
            FROM labels
            WHERE symbol = ? AND resolution = ?
        """
        params: list[object] = [symbol, resolution]
        if venue is not None:
            query += " AND venue = ?"
            params.append(venue)
        query += " ORDER BY ts, horizon_days"
        rows = self._con.execute(query, params).fetchall()
        return [
            LabelValue(
                venue=row[0],
                symbol=row[1],
                resolution=row[2],
                ts=_as_utc(row[3]),
                horizon_days=row[4],
                forward_return=row[5],
                computed_at=_as_utc(row[6]),
            )
            for row in rows
        ]

    def training_dataset_sql(
        self,
        *,
        symbols: Sequence[str] | None = None,
        resolutions: Sequence[str] | None = None,
        horizons: Sequence[int] | None = None,
    ) -> str:
        feature_names = [
            row[0]
            for row in self._con.execute(
                "SELECT DISTINCT feature FROM feature_values ORDER BY feature"
            ).fetchall()
        ]
        if not feature_names:
            raise ValueError("no feature values found; run `quant-desk features` first")

        if horizons is None:
            horizons = [
                row[0]
                for row in self._con.execute(
                    "SELECT DISTINCT horizon_days FROM labels ORDER BY horizon_days"
                ).fetchall()
            ]
        if not horizons:
            raise ValueError("no label horizons found; run `quant-desk features` first")

        where_parts: list[str] = []
        label_where_parts: list[str] = []
        if symbols:
            values = ", ".join(_sql_string(symbol) for symbol in symbols)
            where_parts.append(f"symbol IN ({values})")
            label_where_parts.append(f"symbol IN ({values})")
        if resolutions:
            values = ", ".join(_sql_string(resolution) for resolution in resolutions)
            where_parts.append(f"resolution IN ({values})")
            label_where_parts.append(f"resolution IN ({values})")
        label_where_parts.append(
            f"horizon_days IN ({', '.join(str(int(horizon)) for horizon in horizons)})"
        )
        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        label_where_sql = f" WHERE {' AND '.join(label_where_parts)}"

        feature_columns = ",\n                ".join(
            f"MAX(CASE WHEN feature = {_sql_string(name)} THEN value END) "
            f"AS {_sql_identifier(name)}"
            for name in feature_names
        )
        label_columns = ",\n                ".join(
            f"MAX(CASE WHEN horizon_days = {int(horizon)} THEN forward_return END) "
            f"AS {_sql_identifier(f'label_ret_{horizon}d')}"
            for horizon in horizons
        )
        feature_select = ",\n               ".join(
            f"f.{_sql_identifier(name)}" for name in feature_names
        )
        label_select = ",\n               ".join(
            f"l.{_sql_identifier(f'label_ret_{horizon}d')}" for horizon in horizons
        )

        return f"""
            WITH feature_wide AS (
                SELECT venue, symbol, resolution, ts,
                {feature_columns}
                FROM feature_values{where_sql}
                GROUP BY venue, symbol, resolution, ts
            ),
            label_wide AS (
                SELECT venue, symbol, resolution, ts,
                {label_columns}
                FROM labels{label_where_sql}
                GROUP BY venue, symbol, resolution, ts
            )
            SELECT f.venue, f.symbol, f.resolution, f.ts,
               {feature_select},
               {label_select}
            FROM feature_wide f
            LEFT JOIN label_wide l
                ON f.venue = l.venue
                AND f.symbol = l.symbol
                AND f.resolution = l.resolution
                AND f.ts = l.ts
            ORDER BY f.symbol, f.resolution, f.ts
        """

    def read_training_dataset(
        self,
        *,
        symbols: Sequence[str] | None = None,
        resolutions: Sequence[str] | None = None,
        horizons: Sequence[int] | None = None,
    ) -> tuple[list[str], list[tuple[object, ...]]]:
        cursor = self._con.execute(
            self.training_dataset_sql(
                symbols=symbols,
                resolutions=resolutions,
                horizons=horizons,
            )
        )
        columns = [description[0] for description in cursor.description or []]
        return columns, cursor.fetchall()

    def export_training_dataset(
        self,
        path: Path,
        *,
        symbols: Sequence[str] | None = None,
        resolutions: Sequence[str] | None = None,
        horizons: Sequence[int] | None = None,
    ) -> Path:
        sql = self.training_dataset_sql(
            symbols=symbols,
            resolutions=resolutions,
            horizons=horizons,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        view_name = f"training_dataset_{uuid.uuid4().hex}"
        escaped = str(path.resolve()).replace("'", "''")
        self._con.execute(f"CREATE TEMP VIEW {view_name} AS {sql}")
        try:
            self._con.execute(
                f"COPY (SELECT * FROM {view_name}) TO '{escaped}' "
                "(FORMAT PARQUET, OVERWRITE_OR_IGNORE)"
            )
        finally:
            self._con.execute(f"DROP VIEW IF EXISTS {view_name}")
        return path

    def context_coverage(self) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT category, series_id, COUNT(*) AS rows,
                   MIN(observation_date) AS first_date, MAX(observation_date) AS last_date
            FROM context_series
            GROUP BY category, series_id
            ORDER BY category, series_id
            """
        ).fetchall()
        return [
            {
                "category": row[0],
                "series_id": row[1],
                "rows": row[2],
                "first_date": row[3],
                "last_date": row[4],
            }
            for row in rows
        ]

    def news_coverage(self) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT source, COUNT(*) AS rows, MIN(published_at) AS first_published,
                   MAX(published_at) AS last_published
            FROM news_items
            GROUP BY source
            ORDER BY source
            """
        ).fetchall()
        return [
            {
                "source": row[0],
                "rows": row[1],
                "first_published": _as_utc(row[2]),
                "last_published": _as_utc(row[3]),
            }
            for row in rows
        ]

    def read_latest_news(self, *, limit: int = 5) -> list[NewsItem]:
        rows = self._con.execute(
            """
            SELECT item_id, source, title, link, published_at, summary, fetched_at
            FROM news_items
            ORDER BY published_at DESC NULLS LAST, fetched_at DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()
        return [
            NewsItem(
                item_id=row[0],
                source=row[1],
                title=row[2],
                link=row[3],
                published_at=_as_utc(row[4]) if row[4] is not None else None,
                summary=row[5],
                fetched_at=_as_utc(row[6]),
            )
            for row in rows
        ]

    def read_context_series(self, series_id: str) -> list[ContextPoint]:
        rows = self._con.execute(
            """
            SELECT series_id, category, observation_date, value, source, metadata, fetched_at
            FROM context_series
            WHERE series_id = ?
            ORDER BY observation_date
            """,
            [series_id],
        ).fetchall()
        return [
            ContextPoint(
                series_id=row[0],
                category=row[1],
                observation_date=row[2],
                value=row[3],
                source=row[4],
                metadata=row[5],
                fetched_at=_as_utc(row[6]),
            )
            for row in rows
        ]

    def latest_closes(
        self,
        symbols: Sequence[str],
        resolutions: Sequence[str],
        *,
        venue: str = VENUE,
    ) -> dict[tuple[str, str], float]:
        if not symbols or not resolutions:
            return {}
        symbol_sql = ", ".join(_sql_string(symbol) for symbol in symbols)
        resolution_sql = ", ".join(_sql_string(resolution) for resolution in resolutions)
        rows = self._con.execute(
            f"""
            SELECT symbol, resolution, close
            FROM (
                SELECT symbol, resolution, close,
                       ROW_NUMBER() OVER (
                           PARTITION BY symbol, resolution ORDER BY ts DESC
                       ) AS row_number
                FROM candles
                WHERE venue = ? AND symbol IN ({symbol_sql})
                  AND resolution IN ({resolution_sql})
            )
            WHERE row_number = 1
            """,
            [venue],
        ).fetchall()
        return {(row[0], row[1]): float(row[2]) for row in rows}

    def add_watchlist_symbol(
        self,
        symbol: str,
        asset: str,
        *,
        status: str = "research",
        source: str = VENUE,
        notes: str | None = None,
        added_at: datetime | None = None,
    ) -> WatchlistEntry:
        symbol = symbol.upper()
        asset = asset.upper()
        if not symbol or not asset:
            raise ValueError("watchlist symbol and asset are required")
        if status not in ("research", "tradeable"):
            raise ValueError(f"unsupported watchlist status: {status}")
        added = added_at or utc_now()
        self._con.execute(
            """
            INSERT INTO watchlist (symbol, asset, status, source, notes, added_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol) DO UPDATE SET
                asset = excluded.asset,
                status = excluded.status,
                source = excluded.source,
                notes = excluded.notes
            """,
            [symbol, asset, status, source, notes, added],
        )
        return self.read_watchlist(symbol)[0]

    def read_watchlist(self, symbol: str | None = None) -> list[WatchlistEntry]:
        query = """
            SELECT symbol, asset, status, source, notes, added_at
            FROM watchlist
        """
        params: list[object] = []
        if symbol is not None:
            query += " WHERE symbol = ?"
            params.append(symbol.upper())
        query += " ORDER BY symbol"
        try:
            rows = self._con.execute(query, params).fetchall()
        except duckdb.CatalogException:
            return []
        return [
            WatchlistEntry(
                symbol=row[0],
                asset=row[1],
                status=row[2],
                source=row[3],
                notes=row[4],
                added_at=_as_utc(row[5]),
            )
            for row in rows
        ]

    def save_paper_recommendations(
        self,
        recommendations: Sequence[Recommendation],
        *,
        horizon_days: int,
        created_at: datetime | None = None,
        fee_bps: float = DEFAULT_PAPER_FEE_BPS,
        slippage_bps: float = DEFAULT_PAPER_SLIPPAGE_BPS,
    ) -> int:
        if not recommendations:
            return 0
        created = created_at or utc_now()
        self._con.executemany(
            """
            INSERT INTO paper_recommendations (
                decision_ts, symbol, side, resolution, horizon_days, entry, stop,
                target, stop_pct, target_pct, notional, weight, expected_return,
                probability_up, created_at, fee_bps, slippage_bps
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (decision_ts, symbol, resolution) DO UPDATE SET
                side = excluded.side,
                horizon_days = excluded.horizon_days,
                entry = excluded.entry,
                stop = excluded.stop,
                target = excluded.target,
                stop_pct = excluded.stop_pct,
                target_pct = excluded.target_pct,
                notional = excluded.notional,
                weight = excluded.weight,
                expected_return = excluded.expected_return,
                probability_up = excluded.probability_up,
                fee_bps = excluded.fee_bps,
                slippage_bps = excluded.slippage_bps
            WHERE paper_recommendations.exit_ts IS NULL
            """,
            [
                (
                    recommendation.decision_ts,
                    recommendation.symbol,
                    recommendation.side,
                    recommendation.resolution,
                    horizon_days,
                    recommendation.entry,
                    recommendation.stop,
                    recommendation.target,
                    recommendation.stop_pct,
                    recommendation.target_pct,
                    recommendation.notional,
                    recommendation.weight,
                    recommendation.expected_return,
                    recommendation.probability_up,
                    created,
                    fee_bps,
                    slippage_bps,
                )
                for recommendation in recommendations
            ],
        )
        return len(recommendations)

    def save_decision_log(
        self,
        entries: Sequence[DecisionLogEntry],
    ) -> int:
        if not entries:
            return 0
        self._con.executemany(
            """
            INSERT INTO decision_log (
                decision_ts, symbol, expected_return, probability_up, atr_pct,
                resolutions, tradeable, side, resolution, reason, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (decision_ts, symbol) DO NOTHING
            """,
            [
                (
                    entry.decision_ts,
                    entry.symbol,
                    entry.expected_return,
                    entry.probability_up,
                    entry.atr_pct,
                    json.dumps(list(entry.resolutions)),
                    entry.tradeable,
                    entry.side,
                    entry.resolution,
                    entry.reason,
                    entry.recorded_at,
                )
                for entry in entries
            ],
        )
        return len(entries)

    def read_decision_log(
        self,
        *,
        limit: int | None = None,
    ) -> list[DecisionLogEntry]:
        query = """
            SELECT decision_ts, symbol, expected_return, probability_up, atr_pct,
                   resolutions, tradeable, side, resolution, reason, recorded_at
            FROM decision_log
            ORDER BY decision_ts DESC, symbol
        """
        params: list[object] = []
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        rows = self._con.execute(query, params).fetchall()
        return [
            DecisionLogEntry(
                decision_ts=_as_utc(row[0]),
                symbol=row[1],
                expected_return=row[2],
                probability_up=row[3],
                atr_pct=row[4],
                resolutions=tuple(json.loads(row[5])),
                tradeable=row[6],
                side=row[7],
                resolution=row[8],
                reason=row[9],
                recorded_at=_as_utc(row[10]),
            )
            for row in rows
        ]

    def read_paper_recommendations(
        self,
        *,
        open_only: bool = False,
    ) -> list[PaperRecommendation]:
        query = """
            SELECT decision_ts, symbol, side, resolution, horizon_days, entry, stop,
                   target, stop_pct, target_pct, notional, weight, expected_return,
                   probability_up, created_at, exit_ts, exit_price, exit_reason,
                   gross_return, realized_return, r_multiple, fee_bps, slippage_bps,
                   taken, decided_at, notes, skip_reason
            FROM paper_recommendations
        """
        if open_only:
            query += " WHERE exit_ts IS NULL"
        query += " ORDER BY decision_ts DESC, symbol, resolution"
        rows = self._con.execute(query).fetchall()
        return [
            PaperRecommendation(
                decision_ts=_as_utc(row[0]),
                symbol=row[1],
                side=row[2],
                resolution=row[3],
                horizon_days=row[4],
                entry=row[5],
                stop=row[6],
                target=row[7],
                stop_pct=row[8],
                target_pct=row[9],
                notional=row[10],
                weight=row[11],
                expected_return=row[12],
                probability_up=row[13],
                created_at=_as_utc(row[14]),
                exit_ts=_as_utc(row[15]),
                exit_price=row[16],
                exit_reason=row[17],
                gross_return=row[18],
                realized_return=row[19],
                r_multiple=row[20],
                fee_bps=row[21],
                slippage_bps=row[22],
                taken=row[23],
                decided_at=_as_utc(row[24]),
                notes=row[25],
                skip_reason=row[26],
            )
            for row in rows
        ]

    def set_paper_decision(
        self,
        decision_ts: datetime,
        symbol: str,
        resolution: str,
        *,
        taken: bool,
        decided_at: datetime | None = None,
        notes: str | None = None,
        skip_reason: str | None = None,
    ) -> bool:
        rows = self._con.execute(
            """
            UPDATE paper_recommendations
            SET taken = ?, decided_at = ?, notes = ?, skip_reason = ?
            WHERE decision_ts = ? AND symbol = ? AND resolution = ?
            RETURNING symbol
            """,
            [
                taken,
                decided_at or utc_now(),
                notes,
                skip_reason,
                decision_ts,
                symbol,
                resolution,
            ],
        ).fetchall()
        return bool(rows)

    def update_paper_outcome(
        self,
        recommendation: PaperRecommendation,
        *,
        exit_ts: datetime,
        exit_price: float,
        exit_reason: str,
        gross_return: float,
        realized_return: float,
        r_multiple: float,
    ) -> None:
        self._con.execute(
            """
            UPDATE paper_recommendations
            SET exit_ts = ?, exit_price = ?, exit_reason = ?,
                gross_return = ?, realized_return = ?, r_multiple = ?
            WHERE decision_ts = ? AND symbol = ? AND resolution = ?
            """,
            [
                exit_ts,
                exit_price,
                exit_reason,
                gross_return,
                realized_return,
                r_multiple,
                recommendation.decision_ts,
                recommendation.symbol,
                recommendation.resolution,
            ],
        )

    def start_nightly_run(
        self,
        run_id: str,
        *,
        started_at: datetime,
        refresh_start: datetime,
        refresh_end: datetime,
    ) -> None:
        self._con.execute(
            """
            INSERT INTO nightly_runs (
                run_id, started_at, status, refresh_start, refresh_end
            ) VALUES (?, ?, 'running', ?, ?)
            """,
            [run_id, started_at, refresh_start, refresh_end],
        )

    def finish_nightly_run(
        self,
        run_id: str,
        *,
        finished_at: datetime,
        status: str,
        signals: int,
        recommendations: int,
        saved: int,
        paper_evaluated: int,
        paper_skipped: int,
        warnings: Sequence[str],
        error: str | None = None,
    ) -> None:
        self._con.execute(
            """
            UPDATE nightly_runs
            SET finished_at = ?, status = ?, signals = ?, recommendations = ?,
                saved = ?, paper_evaluated = ?, paper_skipped = ?,
                warnings = ?, error = ?
            WHERE run_id = ?
            """,
            [
                finished_at,
                status,
                signals,
                recommendations,
                saved,
                paper_evaluated,
                paper_skipped,
                json.dumps(list(warnings)),
                error,
                run_id,
            ],
        )

    def read_nightly_runs(self, *, limit: int = 20) -> list[NightlyRun]:
        rows = self._con.execute(
            """
            SELECT run_id, started_at, finished_at, status, refresh_start,
                   refresh_end, signals, recommendations, saved,
                   paper_evaluated, paper_skipped, warnings, error
            FROM nightly_runs
            ORDER BY started_at DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()
        return [
            NightlyRun(
                run_id=row[0],
                started_at=_as_utc(row[1]),
                finished_at=_as_utc(row[2]),
                status=row[3],
                refresh_start=_as_utc(row[4]),
                refresh_end=_as_utc(row[5]),
                signals=row[6],
                recommendations=row[7],
                saved=row[8],
                paper_evaluated=row[9],
                paper_skipped=row[10],
                warnings=tuple(json.loads(row[11] or "[]")),
                error=row[12],
            )
            for row in rows
            if row[1] is not None
        ]

    def latest_candle_times(
        self,
        symbols: Sequence[str],
        resolutions: Sequence[str],
        *,
        venue: str = VENUE,
    ) -> dict[tuple[str, str], datetime]:
        if not symbols or not resolutions:
            return {}
        symbol_sql = ", ".join(_sql_string(symbol) for symbol in symbols)
        resolution_sql = ", ".join(_sql_string(resolution) for resolution in resolutions)
        rows = self._con.execute(
            f"""
            SELECT symbol, resolution, MAX(ts)
            FROM candles
            WHERE venue = ? AND symbol IN ({symbol_sql})
              AND resolution IN ({resolution_sql})
            GROUP BY symbol, resolution
            """,
            [venue],
        ).fetchall()
        return {(row[0], row[1]): _as_utc(row[2]) for row in rows}

    def read_candles(
        self,
        symbol: str,
        resolution: str,
        *,
        venue: str | None = None,
    ) -> list[Candle]:
        query = """
            SELECT venue, symbol, resolution, ts, open, high, low, close, volume,
                   source, ingested_at
            FROM candles
            WHERE symbol = ? AND resolution = ?
        """
        params: list[object] = [symbol, resolution]
        if venue is not None:
            query += " AND venue = ?"
            params.append(venue)
        query += " ORDER BY ts"
        rows = self._con.execute(query, params).fetchall()
        return [
            Candle(
                venue=row[0],
                symbol=row[1],
                resolution=row[2],
                ts=_as_utc(row[3]),
                open=row[4],
                high=row[5],
                low=row[6],
                close=row[7],
                volume=row[8],
                source=row[9],
                ingested_at=_as_utc(row[10]),
            )
            for row in rows
        ]

    def read_funding_rates(
        self,
        symbol: str,
        resolution: str,
        *,
        venue: str | None = None,
    ) -> list[FundingRate]:
        query = """
            SELECT venue, symbol, resolution, ts, funding_rate, source, ingested_at
            FROM funding_rates
            WHERE symbol = ? AND resolution = ?
        """
        params: list[object] = [symbol, resolution]
        if venue is not None:
            query += " AND venue = ?"
            params.append(venue)
        query += " ORDER BY ts"
        rows = self._con.execute(query, params).fetchall()
        return [
            FundingRate(
                venue=row[0],
                symbol=row[1],
                resolution=row[2],
                ts=_as_utc(row[3]),
                funding_rate=row[4],
                source=row[5],
                ingested_at=_as_utc(row[6]),
            )
            for row in rows
        ]

    def read_open_interest(
        self,
        symbol: str,
        resolution: str,
        *,
        venue: str | None = None,
    ) -> list[OpenInterest]:
        query = """
            SELECT venue, symbol, resolution, ts, open, high, low, close, source, ingested_at
            FROM open_interest
            WHERE symbol = ? AND resolution = ?
        """
        params: list[object] = [symbol, resolution]
        if venue is not None:
            query += " AND venue = ?"
            params.append(venue)
        query += " ORDER BY ts"
        rows = self._con.execute(query, params).fetchall()
        return [
            OpenInterest(
                venue=row[0],
                symbol=row[1],
                resolution=row[2],
                ts=_as_utc(row[3]),
                open=row[4],
                high=row[5],
                low=row[6],
                close=row[7],
                source=row[8],
                ingested_at=_as_utc(row[9]),
            )
            for row in rows
        ]

    def record_quality_issues(
        self,
        issues: Iterable[QualityIssue],
        *,
        run_id: str | None = None,
    ) -> int:
        rows = [
            (
                uuid.uuid4().hex,
                run_id,
                issue.symbol,
                issue.resolution,
                issue.issue_type,
                issue.severity,
                issue.details,
                issue.ts,
                utc_now(),
            )
            for issue in issues
        ]
        if not rows:
            return 0
        self._con.executemany(
            """
            INSERT INTO quality_issues
                (issue_id, run_id, symbol, resolution, issue_type, severity, details, ts, detected_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def export_parquet(self, directory: Path) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        exports: list[Path] = []
        for table in (
            "instruments",
            "candles",
            "funding_rates",
            "open_interest",
            "feature_values",
            "labels",
            "ticker_snapshots",
            "context_series",
            "news_items",
            "ingest_runs",
            "watchlist",
            "paper_recommendations",
            "decision_log",
            "nightly_runs",
        ):
            target = directory / f"{table}.parquet"
            escaped = str(target.resolve()).replace("'", "''")
            self._con.execute(
                f"COPY (SELECT * FROM {table}) TO '{escaped}' (FORMAT PARQUET, OVERWRITE_OR_IGNORE)"
            )
            exports.append(target)
        logger.info("exported %d parquet files to %s", len(exports), directory)
        return exports
