from __future__ import annotations

import logging
import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from quant_desk.models import Candle, Instrument, QualityIssue, TickerSnapshot, utc_now

logger = logging.getLogger(__name__)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)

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
"""


class Storage:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(self.path)
        self._con.execute("SET TimeZone='UTC'")
        self._con.execute(SCHEMA_SQL)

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
            SELECT symbol, resolution, COUNT(*) AS rows, MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM candles
            GROUP BY symbol, resolution
            ORDER BY symbol, resolution
            """
        ).fetchall()
        return [
            {
                "symbol": row[0],
                "resolution": row[1],
                "rows": row[2],
                "first_ts": _as_utc(row[3]),
                "last_ts": _as_utc(row[4]),
            }
            for row in rows
        ]

    def read_candles(self, symbol: str, resolution: str) -> list[Candle]:
        rows = self._con.execute(
            """
            SELECT venue, symbol, resolution, ts, open, high, low, close, volume,
                   source, ingested_at
            FROM candles
            WHERE symbol = ? AND resolution = ?
            ORDER BY ts
            """,
            [symbol, resolution],
        ).fetchall()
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
        for table in ("instruments", "candles", "ticker_snapshots", "ingest_runs"):
            target = directory / f"{table}.parquet"
            escaped = str(target.resolve()).replace("'", "''")
            self._con.execute(
                f"COPY (SELECT * FROM {table}) TO '{escaped}' (FORMAT PARQUET, OVERWRITE_OR_IGNORE)"
            )
            exports.append(target)
        logger.info("exported %d parquet files to %s", len(exports), directory)
        return exports
