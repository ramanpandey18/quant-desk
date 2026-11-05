# Quant Desk

Research and recommendation engine for Delta Exchange India perpetual futures.

**Status:** Phase 3 — baseline walk-forward evaluation on top of point-in-time features,
forward-return labels, feature/label quality checks, and wide training-dataset export.
No signals, no execution, no trading keys.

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

Backfill Delta funding-rate and open-interest history for all configured
symbols/timeframes:

```bash
quant-desk --config configs/universe.yaml derivatives --years 3
```

Backfill longer histories for short-coverage symbols from Yahoo Finance:

```bash
quant-desk --fallback-config configs/fallback.yaml fallback --years 2
```

Refresh instrument metadata and take a funding/open-interest snapshot:

```bash
quant-desk --config configs/universe.yaml ingest instruments
quant-desk --config configs/universe.yaml ingest tickers
```

Ingest free macro, DeFi, sentiment, and news context:

```bash
quant-desk --context-config configs/context.yaml context all
quant-desk context coverage
```

Build point-in-time features and forward-return labels:

```bash
quant-desk --config configs/universe.yaml features
quant-desk coverage
```

Run data-quality checks:

```bash
quant-desk --config configs/universe.yaml quality
quant-desk --config configs/universe.yaml quality --dataset derivatives
quant-desk --config configs/universe.yaml quality --dataset features
quant-desk --config configs/universe.yaml quality --dataset all --strict --record
quant-desk quality --venue yahoo
```

Assemble a wide feature/label dataset for modelling:

```bash
quant-desk dataset
quant-desk dataset --symbols BTCUSD ETHUSD --resolutions 4h --horizons 1 3 7
```

Run the baseline walk-forward evaluation:

```bash
quant-desk evaluate --horizon 7
quant-desk evaluate --horizon 1 --baselines zero mean momentum --n-folds 3
quant-desk evaluate --horizon 7 --decision-time all
quant-desk diagnostics --horizon 7 --top 15
quant-desk signals --horizon 7
quant-desk recommend --horizon 7 --capital 100000
quant-desk recommend --horizon 7 --json
```

Send the recommendation summary to Telegram:

```bash
export QUANT_DESK_TELEGRAM_BOT_TOKEN=...
export QUANT_DESK_TELEGRAM_CHAT_ID=...
quant-desk recommend --horizon 7 --notify
```

Log recommendations to the paper-trading journal and evaluate them after the horizon:

```bash
quant-desk recommend --horizon 7 --save
quant-desk paper list
quant-desk paper evaluate
quant-desk paper report
quant-desk paper take BTCUSD --notes "manual paper entry"
quant-desk paper skip ETHUSD --reason "too close to resistance"
quant-desk paper report --scope taken
```

Paper outcomes are net of costs: **5 bps taker fee + 3 bps slippage per side** by default.
Override with `--fee-bps` and `--slippage-bps` when saving. The journal stores the
assumptions and reports gross and net returns. `paper report` adds per-symbol and
per-resolution statistics, R-multiple expectancy, max drawdown, and probability
calibration for closed trades. `take` and `skip` mark what you personally would
have done without affecting the unbiased all-signals validation.

Analyze any Delta perpetual on demand. New coins are added to the research watchlist
instead of the tradeable universe:

```bash
quant-desk analyze BTC
quant-desk analyze BTC --refresh
quant-desk analyze PEPE --add
quant-desk analyze PEPE --json
```

`--add` resolves the Delta contract, records it in `watchlist`, ingests three years of
candles/funding/OI, and builds features. It does not edit `configs/universe.yaml`, so a
new coin remains research-only until you promote it manually. `--refresh` fetches the
last 30 days (`--refresh-days`) and rebuilds features before analysis. Unclosed bars are
excluded from the signal. Per-asset fundamentals are not available yet; news is global
and is not scored per coin. The brief tags obvious coin mentions but does not feed
headlines into the model.

Run the nightly pipeline manually:

```bash
quant-desk nightly
# or
./scripts/nightly.sh
# or
make nightly
```

It refreshes the last 30 days of candles, funding, and OI; refreshes context; rebuilds
features; evaluates open paper trades; checks data readiness; then logs decisions and
saves recommendations. A stale or invalid dataset blocks the run before any new
recommendation is saved. Set `QUANT_DESK_NOTIFY=1` to send the result to Telegram. The
window is controlled by `QUANT_DESK_REFRESH_DAYS`, context ingestion can be skipped
with `QUANT_DESK_INGEST_CONTEXT=0`, and `QUANT_DESK_PAPER=0` logs decisions without
adding paper journal entries. Every run is recorded in the `nightly_runs` ledger.

After each scheduled run, print the manual decision brief:

```bash
quant-desk brief
# or
make brief
```

The brief reads the latest decision snapshot without refetching data. It shows market
tone and breadth, a 1d SMA50/200 trend table, actionable trades with
entry/stop/target/size and a data-backed thesis, the closest rejected near-misses with
blocking reasons, and recent crypto/finance headlines. It is terminal-only and never
places orders. A morning run does not add paper positions, so its brief marks those
ideas as previews.

For a BTC/ETH-only test, point the nightly script at the smaller config and use an
isolated database copy so production decisions stay untouched:

```bash
mkdir -p data/btc-eth-test
cp data/quant_desk.duckdb data/btc-eth-test/quant_desk.duckdb

QUANT_DESK_CONFIG=configs/universe-btc-eth.yaml \
QUANT_DESK_DATA_DIR=data/btc-eth-test \
QUANT_DESK_PAPER=0 \
QUANT_DESK_INGEST_CONTEXT=0 \
./scripts/nightly.sh

quant-desk --config configs/universe-btc-eth.yaml \
  --data-dir data/btc-eth-test brief
```

Install the two per-user launchd jobs:

```bash
./scripts/install_scheduler.sh
launchctl print "gui/$(id -u)/com.quantdesk.morning"
launchctl print "gui/$(id -u)/com.quantdesk.evening"
```

On an IST machine the schedule is:

- `09:00` daily (`com.quantdesk.morning`): after the daily close, decision time `09:00`,
  decision log only; no paper entries.
- US cash open (`com.quantdesk.evening`): two local triggers at `19:00` and `20:00` guarded
  against New York time so it runs at `09:30 ET` all year on weekdays, decision time set to
  the actual run time, paper entries saved.

Logs go to `data/morning.log`, `data/evening.log`, and the matching `.err.log` files.
Telegram alerts are enabled automatically when `.env` contains both
`QUANT_DESK_TELEGRAM_BOT_TOKEN` and `QUANT_DESK_TELEGRAM_CHAT_ID`; override with
`QUANT_DESK_NOTIFY=0 ./scripts/install_scheduler.sh` (or `1` to force).
Remove both jobs with `./scripts/uninstall_scheduler.sh`.

The scheduled jobs use `scripts/nightly.sh`, which honours `QUANT_DESK_DECISION_TIME`
(`HH:MM` IST or `auto`), `QUANT_DESK_PAPER` (`0`/`1`), `QUANT_DESK_INGEST_CONTEXT`, and
`QUANT_DESK_REFRESH_DAYS`. Keep the repository outside `~/Documents`, `~/Desktop`, and
`~/Downloads`; macOS privacy protection blocks launchd from reading those folders.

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
| `quant-desk derivatives` | Backfill Delta funding-rate and open-interest history. |
| `quant-desk features` | Build point-in-time features and forward-return labels. |
| `quant-desk dataset` | Export a wide feature/label Parquet dataset for modelling. |
| `quant-desk evaluate` | Run time-based walk-forward baseline evaluation. |
| `quant-desk diagnostics` | Rank features by cross-sectional and time-series IC. |
| `quant-desk signals` | Train on history and score the latest decision. |
| `quant-desk recommend` | Build risk-sized recommendations from latest signals; `--json` emits machine-readable output, `--notify` sends Telegram, `--save` logs to the paper journal. |
| `quant-desk analyze` | Analyze any coin with technicals, derivatives, macro, sentiment, signals, and a risk-sized recommendation; `--add` onboards a new research-only coin, `--refresh` fetches recent data, `--json` emits machine-readable output. |
| `quant-desk nightly` | Run refresh, features, paper evaluation, readiness checks, decision logging, and recommendation staging in one command. |
| `quant-desk brief` | Show the latest actionable trades, near-misses, reasons, market tone, and crypto/finance headlines. |
| `quant-desk paper list` | List paper recommendations and summary statistics. |
| `quant-desk paper evaluate` | Resolve open paper trades against candle stops, targets, or horizon. |
| `quant-desk paper report` | Show per-symbol/resolution performance, R expectancy, drawdown, and calibration; use `--scope taken` for manual selections. |
| `quant-desk paper take` | Mark the latest recommendation for a symbol as taken in the paper journal. |
| `quant-desk paper skip` | Mark the latest recommendation for a symbol as skipped and store the reason. |
| `quant-desk status` | Show data freshness/readiness, paper state, decision-log state, and recent nightly runs. |
| `quant-desk fallback` | Backfill short histories from Yahoo Finance. |
| `quant-desk quality` | Detect gaps, duplicates, and invalid values. Use `--dataset derivatives` for funding/OI, `--dataset features` for features/labels, `--dataset all` for everything, or `--venue yahoo` for fallback candles. |
| `quant-desk context all` | Ingest all configured context sources. |
| `quant-desk context fred` | Ingest FRED macro series. |
| `quant-desk context defillama` | Ingest protocol TVL and fees. |
| `quant-desk context sentiment` | Ingest the Fear & Greed index. |
| `quant-desk context news` | Ingest RSS headlines. |
| `quant-desk context coverage` | Show context-series and news coverage. |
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
    funding_rates.parquet
    open_interest.parquet
    feature_values.parquet
    labels.parquet
    ticker_snapshots.parquet
    context_series.parquet
    news_items.parquet
    ingest_runs.parquet
    watchlist.parquet
    paper_recommendations.parquet
    decision_log.parquet
    nightly_runs.parquet
    training_dataset.parquet   # generated by `quant-desk dataset`
```

DuckDB tables:

- `instruments` — product specs, contract value, fees, funding interval, launch time.
- `candles` — normalized OHLCV keyed by venue, symbol, resolution, and timestamp.
- `funding_rates` — Delta funding-rate history as reported per interval.
- `open_interest` — Delta open-interest OHLC history in underlying-asset units.
- `feature_values` — long-format point-in-time features keyed by symbol, timeframe, timestamp, and feature name.
- `labels` — forward log returns keyed by symbol, timeframe, timestamp, and horizon.
- `ticker_snapshots` — observed funding, open interest, mark/spot price, and turnover.
- `context_series` — daily macro, DeFi, and sentiment series.
- `news_items` — RSS headlines with source, publication time, and summary.
- `watchlist` — research-only symbols added through `analyze --add`.
- `paper_recommendations` — saved recommendations and their evaluated outcomes.
- `decision_log` — every nightly aggregate decision, including no-trade reasons.
- `nightly_runs` — status ledger for scheduled pipeline runs.
- `ingest_runs` — audit log of every ingestion attempt.
- `quality_issues` — optional recorded data-quality findings.

Delta's candle endpoint returns the newest page first and caps a response at 4,000 bars.
The collector paginates backwards until the requested start date is reached. This is
required for multi-year 4h history.

The same endpoint provides funding and open-interest history with `FUNDING:<symbol>`
and `OI:<symbol>`. Funding values are stored as Delta reports them (percentage points
per funding interval). Open-interest values are stored in underlying-asset units, not
contracts or USD. Delta does not expose a native historical liquidation endpoint.

Derivative quality checks cover missing bars, duplicate/misaligned timestamps,
non-finite funding rates, negative or non-finite OI, and invalid OI OHLC bounds.

Feature engineering is point-in-time. Funding and OI are aligned to each candle with an
as-of join, and macro/sentiment context is lagged by one calendar day. Forward labels are
stored separately in `labels` so they cannot leak into model inputs. The first feature set
covers price/trend, volatility, volume, funding, OI, macro, and sentiment. External
liquidation history is intentionally excluded; Delta has no native liquidation endpoint,
so OI flush and deleveraging features are used instead.

Feature/label quality checks catch non-finite values, orphan timestamps, constant
features, features that stop early, duplicate labels, invalid horizons, missing horizons,
and labels whose future candle is not available. `quant-desk dataset` pivots the long
feature store into one row per symbol/timeframe/timestamp with feature columns and
`label_ret_<horizon>d` columns, then writes Parquet.

The evaluation harness uses expanding walk-forward folds. Training labels are purged so
their forward horizon ends before each test window starts. It compares zero, historical
mean, and momentum baselines plus standardized ridge and gradient-boosted regressions, and
reports MAE, RMSE, directional accuracy, Pearson IC, and rank IC per fold and overall. This
is a leakage-safe benchmark for the later model stage.

By default, evaluation selects the latest bar closed before the 21:00 IST decision
(15:30 UTC), keeping one 4h and one 1d row per symbol per decision. Labels stay
close-to-close from each selected bar. Use `--decision-time all` to evaluate every bar,
or pass another `HH:MM` IST value. Tune the tree model with `--gbm-iterations`,
`--gbm-learning-rate`, and `--gbm-leaves`.

`quant-desk diagnostics` ranks each feature by mean cross-sectional Spearman IC
(across symbols at the same decision time) and by mean time-series IC (within each
symbol/timeframe), with dispersion and sign-consistency columns to show stability.

`quant-desk signals` trains per timeframe on all history before the label-purge cutoff,
then scores the latest 21:00 IST decision. It emits an expected forward return and a
time-calibrated probability of a positive return for each symbol/timeframe.

`quant-desk recommend` blends 1d (70%) and 4h (30%) signals per symbol, selects at most
three long/short candidates, and sizes them inside a gross deployment cap. It uses
ATR-based stops, a 2R minimum target, a per-asset cap, and a total stop-risk cap. Defaults
are conservative: 5% deployment, 15% max per asset, 2% max total stop risk, and a 0.5%
minimum expected return. It prints manual recommendations only; it never places orders.

`--notify` sends the same summary to Telegram when
`QUANT_DESK_TELEGRAM_BOT_TOKEN` and `QUANT_DESK_TELEGRAM_CHAT_ID` are configured. A
no-trade decision is also sent so the nightly run is explicit.

`quant-desk analyze` is the single-asset research path. It returns the latest closed-bar
technicals, derivative and context values, per-timeframe signals, an aggregate view, and
an optional risk-sized recommendation, plus warnings for stale data or missing
fundamentals. The backend is deterministic and reusable from a future web service.

Yahoo fallback candles are stored with `venue = 'yahoo'` and `source = 'yahoo_chart'`.
They never overwrite Delta candles. Yahoo `1h` data is resampled into UTC-aligned 4h
bars; `1d` data is stored directly. Yahoo caps `1h` history at roughly 720 days.

## Context sources

All current context sources are free and require no API keys:

- **FRED CSV** — dollar index, Treasury yields, real yields, breakevens, VIX, S&P 500,
  credit spreads, WTI, CPI, and the Fed balance sheet.
- **DeFiLlama** — daily TVL and fees for Aave and Uniswap.
- **alternative.me** — daily Fear & Greed index history.
- **RSS** — CoinDesk, Cointelegraph, Decrypt, and MarketWatch headlines.

Context is configured in [`configs/context.yaml`](configs/context.yaml). Add or remove
series, protocols, and feeds there. `context_series` uses a stable `series_id` such as
`fred:DGS10`, `defillama:aave:tvl`, or `fear_greed`, so new sources do not require schema
changes.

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

Yahoo fallback history is configured in [`configs/fallback.yaml`](configs/fallback.yaml)
for `XAUTUSD`, `XMRUSD`, and `ZECUSD`. Delta remains the execution-venue reference.

Fallback validation against overlapping Delta bars:

| Symbol | 4h return correlation | 1d return correlation |
|---|---:|---:|
| XAUTUSD | 0.984 | 0.998 |
| XMRUSD | 0.979 | 0.993 |
| ZECUSD | 0.993 | 0.999 |

Yahoo history is not complete. Known 4h gaps affect all three fallback symbols on
2025-10-28 and 2025-11-28; XAUTUSD also has a multi-day gap around 2026-04-23 to
2026-04-27. Daily bars are missing 2026-10-29. Treat fallback features as research data,
not execution prices, and keep Delta as the source of truth when both venues overlap.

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

1. **Phase 0 — foundation:** scaffold, Delta ingestion, storage, quality checks. *(done)*
2. **Phase 1 — context:** FRED, DeFiLlama, Fear & Greed, and RSS. *(done)*
3. **Phase 1B — history and flow:** Yahoo fallback candles, Delta-native funding/OI history, and derivative quality checks *(done)*; external liquidation history not used.
4. **Phase 2A — features:** point-in-time trend, volatility, funding, OI, macro, and sentiment features with forward-return labels, quality checks, and wide dataset export. *(done)*
5. **Phase 3 — models:** time-based walk-forward baseline evaluation *(in progress)*, calibrated probabilities, then tree models.
6. **Phase 4 — recommendations:** portfolio construction, risk limits, and Telegram delivery. *(done)*
7. **Phase 4B — on-demand analysis:** single-asset analysis, research watchlist onboarding, and data refresh. *(done)*
8. **Phase 5 — paper trading:** morning daily-close and evening US-open decisions, fill journal, evaluation. *(pipeline done; collecting outcomes)*
9. **Phase 6 — canary:** manual live execution with 5–10% of capital and hard kill switches.
