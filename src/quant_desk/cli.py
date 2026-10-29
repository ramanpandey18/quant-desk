from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from quant_desk.config import Settings, load_universe
from quant_desk.constants import SUPPORTED_RESOLUTIONS
from quant_desk.http import DeltaClient
from quant_desk.ingestion.delta import DeltaIngestor, IngestResult
from quant_desk.logging import configure_logging
from quant_desk.models import utc_now
from quant_desk.quality import check_storage
from quant_desk.storage import Storage

logger = logging.getLogger(__name__)


def parse_when(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def resolve_window(
    *,
    start: str | None,
    end: str | None,
    years: float,
) -> tuple[datetime, datetime]:
    end_dt = parse_when(end) if end else utc_now()
    start_dt = parse_when(start) if start else end_dt - timedelta(days=365.25 * years)
    if start_dt >= end_dt:
        raise ValueError("start must be before end")
    return start_dt, end_dt


def _settings_from_args(args: argparse.Namespace) -> Settings:
    overrides: dict[str, object] = {}
    if getattr(args, "data_dir", None):
        overrides["data_dir"] = Path(args.data_dir)
    if getattr(args, "log_level", None):
        overrides["log_level"] = args.log_level
    settings = Settings(**overrides)
    settings.prepare_directories()
    return settings


def _print_results(results: Sequence[IngestResult]) -> int:
    failures = 0
    for result in results:
        if result.status != "success":
            failures += 1
        print(
            f"{result.status:7} {result.dataset:11} {result.symbol or '-':10} "
            f"{result.resolution or '-':4} {result.rows:8d} {result.error or ''}"
        )
    return failures


def _cmd_init_db(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path) as storage:
        print(f"initialized {storage.path}")
    return 0


def _cmd_coverage(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path) as storage:
        rows = storage.coverage()
    if not rows:
        print("no candle data")
        return 0
    print(f"{'SYMBOL':10} {'RES':4} {'ROWS':>8}  {'FIRST':19}  {'LAST':19}")
    for row in rows:
        first = row["first_ts"].strftime("%Y-%m-%d %H:%M:%S") if row["first_ts"] else "-"
        last = row["last_ts"].strftime("%Y-%m-%d %H:%M:%S") if row["last_ts"] else "-"
        print(f"{row['symbol']:10} {row['resolution']:4} {row['rows']:8d}  {first:19}  {last:19}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    with Storage(settings.duckdb_path) as storage:
        paths = storage.export_parquet(settings.parquet_dir)
    for path in paths:
        print(path)
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(args.config)

    if args.dataset == "candles":
        start_dt, end_dt = resolve_window(start=args.start, end=args.end, years=args.years)
        with DeltaClient(
            settings.delta_base_url,
            timeout_seconds=settings.delta_timeout_seconds,
            max_retries=settings.delta_max_retries,
            pause_seconds=settings.delta_request_pause_seconds,
            user_agent=settings.user_agent,
        ) as client, Storage(settings.duckdb_path) as storage:
            ingestor = DeltaIngestor(client, storage, universe, settings)
            results = [
                ingestor.ingest_candles(
                    symbol=symbol,
                    resolution=args.resolution,
                    start=start_dt,
                    end=end_dt,
                )
                for symbol in ingestor.resolve_symbols(args.symbols)
            ]
        return 1 if _print_results(results) else 0

    with DeltaClient(
        settings.delta_base_url,
        timeout_seconds=settings.delta_timeout_seconds,
        max_retries=settings.delta_max_retries,
        pause_seconds=settings.delta_request_pause_seconds,
        user_agent=settings.user_agent,
    ) as client, Storage(settings.duckdb_path) as storage:
        ingestor = DeltaIngestor(client, storage, universe, settings)
        if args.dataset == "instruments":
            results = [ingestor.ingest_instruments(args.symbols)]
        else:
            results = ingestor.ingest_tickers(args.symbols)
    return 1 if _print_results(results) else 0


def _cmd_backfill(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(args.config)
    start_dt, end_dt = resolve_window(start=args.start, end=args.end, years=args.years)
    with DeltaClient(
        settings.delta_base_url,
        timeout_seconds=settings.delta_timeout_seconds,
        max_retries=settings.delta_max_retries,
        pause_seconds=settings.delta_request_pause_seconds,
        user_agent=settings.user_agent,
    ) as client, Storage(settings.duckdb_path) as storage:
        ingestor = DeltaIngestor(client, storage, universe, settings)
        results = ingestor.backfill(
            start=start_dt,
            end=end_dt,
            symbols=args.symbols,
            resolutions=args.resolutions,
        )
    print(f"window: {start_dt.isoformat()} -> {end_dt.isoformat()}")
    return 1 if _print_results(results) else 0


def _cmd_quality(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    universe = load_universe(args.config)
    symbols = args.symbols or universe.symbol_names
    resolutions = args.resolutions or universe.timeframes
    with Storage(settings.duckdb_path) as storage:
        issues = check_storage(storage, symbols=symbols, resolutions=resolutions)
        if args.record:
            storage.record_quality_issues(issues)

    errors = 0
    for issue in issues:
        if issue.severity == "error":
            errors += 1
        print(
            f"{issue.severity:7} {issue.symbol:10} {issue.resolution:4} "
            f"{issue.issue_type:24} {issue.details}"
        )
    print(f"issues: {len(issues)} (errors: {errors})")
    if args.strict and errors:
        return 1
    return 0


def _add_common_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="path to universe YAML (default: configs/universe.yaml)",
    )
    parser.add_argument("--data-dir", default=argparse.SUPPRESS, help="override data directory")
    parser.add_argument("--log-level", default=argparse.SUPPRESS, help="override log level")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-desk",
        description="Research and recommendation engine for Delta India perpetual futures.",
    )
    parser.add_argument(
        "--config",
        default="configs/universe.yaml",
        help="path to universe YAML (default: configs/universe.yaml)",
    )
    parser.add_argument("--data-dir", help="override data directory")
    parser.add_argument("--log-level", help="override log level")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_db = subparsers.add_parser("init-db", help="create the DuckDB schema")
    _add_common_overrides(init_db)

    coverage = subparsers.add_parser("coverage", help="show candle coverage by symbol and timeframe")
    _add_common_overrides(coverage)

    export = subparsers.add_parser("export", help="export DuckDB tables to Parquet")
    _add_common_overrides(export)

    ingest = subparsers.add_parser("ingest", help="ingest a single dataset")
    _add_common_overrides(ingest)
    ingest_sub = ingest.add_subparsers(dest="dataset", required=True)

    products = ingest_sub.add_parser("instruments", help="refresh instrument metadata")
    _add_common_overrides(products)
    products.add_argument("--symbols", nargs="+", help="subset of universe symbols")

    tickers = ingest_sub.add_parser("tickers", help="snapshot funding, OI, and prices")
    _add_common_overrides(tickers)
    tickers.add_argument("--symbols", nargs="+", help="subset of universe symbols")

    candles = ingest_sub.add_parser("candles", help="fetch one symbol/timeframe")
    _add_common_overrides(candles)
    candles.add_argument("--symbols", nargs="+", required=True)
    candles.add_argument("--resolution", choices=sorted(SUPPORTED_RESOLUTIONS), required=True)
    candles.add_argument("--start", help="UTC ISO date/time, e.g. 2024-01-01")
    candles.add_argument("--end", help="UTC ISO date/time (default: now)")
    candles.add_argument("--years", type=float, default=3.0, help="window size if --start is omitted")

    backfill = subparsers.add_parser("backfill", help="backfill all configured symbols/timeframes")
    _add_common_overrides(backfill)
    backfill.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    backfill.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    backfill.add_argument("--start", help="UTC ISO date/time")
    backfill.add_argument("--end", help="UTC ISO date/time (default: now)")
    backfill.add_argument("--years", type=float, default=3.0, help="window size if --start is omitted")

    quality = subparsers.add_parser("quality", help="run candle data-quality checks")
    _add_common_overrides(quality)
    quality.add_argument("--symbols", nargs="+", help="subset of universe symbols")
    quality.add_argument(
        "--resolutions",
        nargs="+",
        choices=sorted(SUPPORTED_RESOLUTIONS),
        help="subset of timeframes",
    )
    quality.add_argument("--record", action="store_true", help="store issues in DuckDB")
    quality.add_argument("--strict", action="store_true", help="exit 1 when errors are found")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = _settings_from_args(args)
    configure_logging(settings.log_level)

    if args.command == "init-db":
        return _cmd_init_db(args)
    if args.command == "coverage":
        return _cmd_coverage(args)
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "ingest":
        return _cmd_ingest(args)
    if args.command == "backfill":
        return _cmd_backfill(args)
    if args.command == "quality":
        return _cmd_quality(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
