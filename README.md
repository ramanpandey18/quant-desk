# Quant Desk

Research and recommendation engine for Delta Exchange India perpetual futures.

**Status:** Phase 0 — market-data foundation. No signals, no execution, no trading keys.

Quant Desk is a local research system. It collects public market data, validates it, and
will later produce ranked, explainable trade recommendations for a small universe of
Delta India perpetuals. Orders are placed manually by the operator.

## Safety boundary

- Recommendation-only. There is no order-placement code.
- No trading API key is required. The current phase uses only public market data.
- A future optional phase may use a Delta **Read Data** key to read positions and fills.
- Never commit API keys or `.env`.

## Universe

The v1 universe is defined in [`configs/universe.yaml`](configs/universe.yaml):

`BTCUSD`, `ETHUSD`, `XAUTUSD`, `SOLUSD`, `ZECUSD`, `AAVEUSD`, `UNIUSD`,
`DOGEUSD`, `AVAXUSD`, `LINKUSD`, `NEARUSD`, `XMRUSD`.

XAUT is treated as a gold proxy for feature engineering. XMR is capped at 3% of equity
because its book is thin relative to the majors.

## Quick start

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Or:

```bash
make setup
```

Initialize the database and check the universe:

```bash
quant-desk init-db
quant-desk --config configs/universe.yaml coverage
```

Backfill 3 years of 4h and 1d candles for all configured symbols:

```bash
quant-desk --config configs/universe.yaml backfill --years 3
```

Refresh instrument metadata and take a funding/open-interest snapshot:

```bash
quant-desk --config configs/universe.yaml ingest instruments
quant-desk --config configs/universe.yaml ingest tickers
```

Run data-quality checks:

```bash
quant-desk --config configs/universe.yaml quality
quant-desk --config configs/universe.yaml quality --strict --record
```

Export the DuckDB tables to Parquet:

```bash
quant-desk --config configs/universe.yaml export
```

## Commands

| Command | Purpose |
|---|---|
| `quant-desk init-db` | Create the DuckDB schema. |
| `quant-desk coverage` | Show row counts and first/last timestamps. |
| `quant-desk ingest instruments` | Refresh product specs and fees. |
| `quant-desk ingest tickers` | Snapshot mark price, funding, OI, and turnover. |
| `quant-desk ingest candles` | Fetch one symbol and timeframe. |
| `quant-desk backfill` | Backfill all configured symbols/timeframes. |
| `quant-desk quality` | Detect gaps, duplicates, and invalid OHLCV. |
| `quant-desk export` | Export tables to `data/parquet/`. |

All timestamps are UTC. Use ISO dates such as `--start 2024-01-01` or
`--start 2024-01-01T00:00:00Z`.

## Data layout

```text
data/
  quant_desk.duckdb
  parquet/
    instruments.parquet
    candles.parquet
    ticker_snapshots.parquet
    ingest_runs.parquet
```

DuckDB tables:

- `instruments` — product specs, contract value, fees, funding interval, launch time.
- `candles` — normalized OHLCV keyed by venue, symbol, resolution, and timestamp.
- `ticker_snapshots` — observed funding, open interest, mark/spot price, and turnover.
- `ingest_runs` — audit log of every ingestion attempt.
- `quality_issues` — optional recorded data-quality findings.

Delta's candle endpoint returns the newest page first and caps a response at 4,000 bars.
The collector paginates backwards until the requested start date is reached. This is
required for multi-year 4h history.

## Coverage caveat

Historical coverage begins when each contract launched on Delta India. Recent listings
do not have multi-year history:

| Symbol | Delta launch |
|---|---|
| BTCUSD | 2023-12-18 |
| ETHUSD | 2024-02-05 |
| SOLUSD | 2024-04-08 |
| DOGEUSD / AVAXUSD | 2024-04-08 |
| LINKUSD | 2024-04-10 |
| UNIUSD | 2024-04-15 |
| NEARUSD | 2024-04-18 |
| AAVEUSD | 2024-05-06 |
| ZECUSD | 2025-10-06 |
| XMRUSD | 2026-01-15 |
| XAUTUSD | 2026-04-17 |

A later phase will add a fallback source for longer histories and for assets whose Delta
history is too short for model training. Delta stays the execution-venue reference.

## Development

```bash
make lint
make test
```

Tests do not call the live API. The live smoke test is intentionally manual:

```bash
quant-desk --data-dir /tmp/quant-desk-smoke backfill --symbols BTCUSD --resolutions 4h --years 1
quant-desk --data-dir /tmp/quant-desk-smoke coverage
```

## Roadmap

1. **Phase 0 — foundation:** scaffold, Delta ingestion, storage, quality checks. *(current)*
2. **Phase 1 — context:** Coinalyze, DefiLlama, FRED, yfinance, Fear & Greed, news/RSS.
3. **Phase 2 — features:** trend, volatility, funding, OI, basis, macro, and sentiment features.
4. **Phase 3 — models:** baseline rules, walk-forward validation, calibrated probabilities.
5. **Phase 4 — recommendations:** portfolio construction, risk limits, Telegram delivery.
6. **Phase 5 — paper trading:** nightly 21:00 IST decisions, fill journal, evaluation.
7. **Phase 6 — canary:** manual live execution with 5–10% of capital and hard kill switches.
