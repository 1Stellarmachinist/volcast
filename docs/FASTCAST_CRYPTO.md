# Fastcast crypto book

This is the profile in `configs/fastcast.toml`. `volcast.fastcast` is the
math. `volcast.kalshi_perp` is the venue. Neither one goes live unless a
perp client is constructed with `dry_run=False` and `allow_live=True`.

## What the book does

Three legs, each an expected log-return over the next 24 hourly bars:

| Leg | Input | On when |
|---|---|---|
| `momentum` | 168-hour log return, divided by 7 | Health gate |
| `reversal` | minus the 72-hour log return, divided by 3 | Health gate |
| `chronos` | injected Chronos-3-mini median close path, summed over the horizon | Health gate, and only if a pipeline was passed |

A fresh process has no scored holds, so every leg weighs 0 and the target
book is flat. After 14 holds, a leg turns on only if its sign agreed with
the realized return at least half the time, the sum of
`sign(prediction) * realized` is positive, and the forecast RMSE is under
3 times the realized standard deviation. Otherwise that leg stays off.
Score the forecast from prices. A fill is not required, and it is not a
reason to trade before the window exists.

The healthy legs are averaged. Funding, the taker round-trip hurdle
(24 bps), the EMA trend gate, inventory skew, and the adverse-entry rule
then run in `filter_score`. Names that survive are ranked inside the
venue, vol-targeted, capped at 15% of equity per name and 80% gross, and
clipped so a 15-minute check cannot turn over more than 0.40 of gross
weight. If a correlation matrix is passed, the weaker of two same-sign
names correlated above 0.85 is dropped. A long and a short of two
correlated names is the hedge and is kept.

Stops still run on the 15-minute clock: hard stop at -15% ROE, ratchet
from +8% ROE, 7-day timeout. The loaded ladder is 8 / 15 / 30 / 50 / 100
with locks 30 / 45 / 60 / 75 / 85. `DslConfig()` with no arguments is still
the original 8 / 12 / 16 / 20 / 24 ladder. Leverage in the profile is 1.
Gross notional is capped at 0.8 of equity, under the exchange's displayed
BTC leverage (about 4.8x at a small size on 2026-12-08, and lower for a
larger notional). The entry gate is unchanged in shape: 15% daily loss,
25% drawdown, 8 entries a day. The profile uses 5 consecutive losses
before the 60-minute cooldown. `RiskLimits()` with no arguments is still 3.

The universe is the 19 crypto perps on the public markets list on
2026-12-08. A name is eligible on a rebalance only when the caller passes
a trailing 24h notional volume of at least $2M. `xyz` may be empty.

## Why this, and what the hourly study actually showed

Public data, pulled 2026-12-08 from unauthenticated margin endpoints:

* `GET /trade-api/v2/margin/markets?status=active` — 19 markets with
  `asset_class=Crypto`. BTC open interest about $27.4M, 24h notional about
  $330M, `leverage_estimate` 4.80, `funding_cap` 0.02, `funding_deadband`
  0.0001. ETH about $159M 24h volume, SOL about $38M, then a long tail
  under $10M. WLD was about $0.16M.
* Hourly trade candles (`period_interval=60`) and
  `GET /margin/funding_rates/historical` for the 13 names listed by
  2026-06-09: BTC, ETH, SOL, XRP, HYPE, DOGE, BCH, LINK, LTC, SUI, kSHIB,
  NEAR, ZEC. ADA, BNB, AAVE, VVV, WLD, and UNI listed later and were not
  in this panel. 4318 hours, 2026-06-09 16:00 UTC through 2026-12-08 01:00
  UTC. Split at the midpoint, 2026-09-08 12:00 UTC.
* Costs: 12 bps times the sum of absolute weight changes (taker, charged
  when the weight is set). Funding from the historical prints, longs pay a
  positive rate. The position that earns bar t is the weight from bar t-1.
  Dollar-neutral rank, gross 0.8, a name eligible only if its trailing 24h
  notional was at least $2M. Sharpe is the hourly mean divided by the
  hourly standard deviation, times `sqrt(365 * 24)`.

Test half (2158 hours), daily hold of the signal:

| Rule | Selection Sharpe (through Sep 8) | Test Sharpe | Test total | Test max drawdown |
|---|---:|---:|---:|---:|
| 7-day momentum | -0.80 | -1.63 | -10.5% | -21.0% |
| 3-day momentum | -0.08 | -2.34 | -14.8% | -24.6% |
| 1-day reversal | -3.32 | +0.03 | -0.7% | -14.3% |
| 3-day reversal | -3.78 | -0.16 | -1.9% | -11.3% |
| 7-day reversal | -2.42 | -0.34 | -2.9% | -18.1% |
| BTC held |  | -3.51 | -39.2% | -52.2% |

The same 7-day momentum signal, rebalanced every hour instead of every 24
hours, had test Sharpe -4.52, total -25.3%, max drawdown -33.6%, and about
2.83 of L1 turnover per day. The faster book paid for the extra trades and
did not pick up a better signal. That is why the alpha refreshes daily and
the 15-minute loop only tightens risk. Kalshi does not serve a 15-minute
perp candle (`period_interval` is 1, 60, or 1440).

A health blend that traded 7-day momentum and 3-day reversal only after
each leg's trailing 14-day net was positive did not fix the test half
(Sharpe about -1.5, total about -9%, drawdown about -16.5%, in the market
most of the time). It is still the right shape: the unconditional book
lost money, and a leg that has not earned its last 14 holds does not get
a position. The number is not a claim that the gate makes money. It is the
reason the default book is flat.

Nothing in the selection half survived as a winner in the test half.
Reversal looked less bad out of sample and was the worst in sample.
Momentum was the owner's Hyperliquid claim; on this Kalshi window it lost,
and it lost more when it was refreshed every hour. Median pairwise hourly
correlation on the panel was about 0.65, which is why the same-sign cap
exists even though it is a risk limit and not an alpha. BTC itself was in
a drawdown in the second half. A dollar-neutral book lost less than holding
BTC. That is not a profit.

Sample limits, stated so they are not rounded off later: one six-month
window, one venue, 13 names, trade-price closes rather than the bid/ask
you would actually cross, no queue, taker fees with zero slippage, and
funding only at the printed hours (1939 of 7063 prints were nonzero, and
those averaged about 0.22 bps per window). Names that listed after 9 June
are absent, so
this is not the live 19-name book. Chronos-3 was not walk-forwarded. The
model card says even mini beats Chronos-2 zero-shot on public benchmarks;
that is not a Kalshi result. A Celeron measurement in the local export was
about 70 seconds for chronos-3-tiny on 20 assets. Mini is 46M parameters
and the card's "CPUs with few cores" model. Base is 473M and the card says
it needs a GPU. The inference budget is 8 minutes. If mini misses it, skip
the leg for that hold and leave momentum and reversal to the health gate.

Funding is not a Chronos target. The local export repeated one current
rate across every bar. The cost filter uses the window rate pro-rated to
the bar (`funding_per_bar_from_window`), with the 0.01% deadband and the
2% cap. Passing the 8-hour rate in as `funding_per_bar` overstates the
penalty by 8 on an hourly bar and by 32 on a 15-minute bar.

Vol annualization uses `365 * 24 * 60 / bar_minutes`. Hourly is 8760.
Four-hour is 2190. The local `periodsPerYear: 365` on 4-hour bars
understates vol by `sqrt(6)` and oversizes the book. A config whose
`periods_per_year` does not match `forecast.bar_minutes` is rejected.

## What a Hummingbot controller has to follow

Import the profile with `load_fastcast_config`. Do not construct the book
from `DslConfig()` or `RiskLimits()` alone if you want this profile: those
two no-argument constructors still build the previous ladder and the
previous 3-loss cooldown.

```python
from volcast.fastcast import (
    ForecastHealth,
    build_signal,
    load_fastcast_config,
)
from volcast.kalshi_perp import KalshiPerpClient, KalshiPerpData, PerpOrderRequest

cfg = load_fastcast_config("configs/fastcast.toml")
health = ForecastHealth(
    window=cfg.ensemble.health_window,
    min_observations=cfg.ensemble.health_min_observations,
    min_hit_rate=cfg.ensemble.health_min_hit_rate,
    blowout_multiple=cfg.ensemble.health_blowout_multiple,
)
```

`build_signal(closes, cfg, health, chronos_mu=None)` returns the expected
return. Put it on `MarketState.mu`. Put the pro-rated funding on
`funding_per_bar`. Call `plan_targets(state, cfg, gate, correlation=corr,
volume_usd=vol)`. `correlation` and `volume_usd` are keyword-optional; the
old three-argument call still runs, and without a correlation matrix the
cap does not apply.

`plan_targets`, `MarketState`, `filter_score`, `DslBook`, `RiskGate`,
`rank_within_venues`, and `size_within_venues` keep their names.
`KalshiClient` and `OrderRequest` are unchanged and still reject a perp
price outside (0, 1).

New names: `build_signal`, `ForecastHealth`, `crypto_tiers`,
`crypto_periods_per_year`, `annualized_vol`, `KALSHI_CRYPTO_PERPS`,
`KalshiPerpClient`, `KalshiPerpData`, `PerpOrderRequest`.

Changed defaults on `FastcastConfig` / the toml, which a controller that
constructed `FastcastConfig()` will pick up:

* `forecast.model_id` is `amazon/chronos-3-mini`, not `amazon/chronos-3-base`.
* `forecast.bar_minutes` is 60 and `horizon_bars` is 24. The rebalance
  interval stays 15 and is no longer required to equal the bar.
* `forecast.funding_as_target` defaults false. Frames omit funding unless
  it is set and every symbol has a per-bar series.
* `venues.crypto` is the 19 `KX*PERP` tickers. `venues.xyz` may be empty.
* `sizing.periods_per_year` must be 8760 for the hourly bar. `max_weight`
  is 0.15. `max_gross` is 0.80. `max_turnover` is 0.40.
* `risk.max_consecutive_losses` in the profile is 5.
* `dsl.tiers` in the profile is `crypto_tiers()`, not `default_tiers()`.

Chronos is still injected. The package does not import torch. The CPU-only
install (`pip install -e .` without the `chronos` extra) is the supported
path. `chronos-forecasting>=3.0` is what the model card asks for, and it is
not a required dependency.

`bid` on a perp buys the contract. `ask` sells it. Price is a fixed-point
dollar string with four decimals. Count is a fixed-point contract count.
`KXBTCPERP` contract size is 0.0001 BTC. Do not send the coin price.

## Paper dashboard

The runner is paper only. It constructs `KalshiPerpClient(dry_run=True)` and
never sets `allow_live`. Fills are simulated locally at the public mark plus
the 0.12% taker fee. Marks, hourly candles, and the funding estimate are
unauthenticated GETs. The process starts without a Kalshi key. If both
`VOLCAST_KALSHI_API_KEY` and `VOLCAST_KALSHI_PRIVATE_KEY_PATH` are set, those
are the only credentials it will read, and they still do not turn dry-run off.

```powershell
.venv\Scripts\python -m volcast.fastcast.paper
.venv\Scripts\python -m volcast.fastcast.paper --once
```

Leave it running. The first pass writes the files; after that it sleeps for
the 15-minute risk interval. The signal refreshes once a day. Chronos is
used only when the `chronos` package is installed and
`VOLCAST_FASTCAST_CHRONOS` is not `0`. On this CPU-only machine it is skipped,
and momentum and reversal still get scored. The book is flat until a leg has
14 scored holds. Scoring uses prices, so the runner does not trade just to
fill that window.

Files, in the same directory the research API reads (`FASTTRADE_OUT`, default
`C:\Users\Daniel\fasttrade\live\out`):

| File | What it is |
|---|---|
| `fastcast-fills.jsonl` | time, ticker, side (`bid`/`ask`), qty, price, fee, reason (`rebalance`, `stop`, `ratchet`, `timeout`) |
| `fastcast-equity.jsonl` | time, equity, gross notional, net P&L, drawdown in dollars, funding paid |
| `fastcast-positions.json` | current positions with ROE and the stop level, plus the resume snapshot |
| `fastcast-health.jsonl` | each leg on/off, hit rate, scored holds, and the risk-gate state |

Restarting the process loads that snapshot and continues. A fill that was
appended without a matching snapshot is applied once.

The API, on the research router, reads those files and does not place orders:

* `GET /api/research/fastcast/summary`
* `GET /api/research/fastcast/positions`
* `GET /api/research/fastcast/fills?limit=50&offset=0` (newest first)
* `GET /api/research/fastcast/equity`
* `GET /api/research/fastcast/health`

The page is `/fastcast`. The signed-in penny board links to it as
**Fastcast Paper**. It shows a PAPER badge, summary tiles, equity and
drawdown, open positions, recent fills, and a plain-language note while the
legs are still inside the first 14 holds. An empty directory says so instead
of drawing an empty chart.

On the computer, after `npm run build` in `web/`:

```powershell
.venv\Scripts\python tools\launch.py --no-open
```

Open `http://localhost:8000/fastcast`. During UI work, the Vite server is
`http://localhost:5173/fastcast` and it proxies `/api` to port 8000.

The phone has to reach that server. `tools/launch.py` binds `127.0.0.1` by
default, which a phone cannot open. On the same Wi-Fi:

```powershell
.venv\Scripts\python tools\launch.py --host 0.0.0.0 --no-open
```

Then open `http://<this-computer's-LAN-ip>:8000/fastcast`. The page does not
ask for a passkey; it only reads the paper files. Keep the bind on the LAN.
The runner and the API have to be the same machine, or they have to share
`FASTTRADE_OUT`, because the page is a view of those files.

## Still open

* Confirm after 2026-12-17 that the decimal-order-entry rollout did not
  change the create-order body. The client already sends the fixed-point
  dollar string the current schema shows.
* `GET /margin/fills` is not mapped. `fills()` raises instead of calling
  the event-contract route.
* The other 15 local files (V2 fork, base template, simulation plans) were
  not in this checkout. The six that were are the export this profile
  disagrees with: 4-hour tiny, one funding rate repeated, `periodsPerYear`
  365, ratchet locks that repeat 30%, cooldown after 5 losses (that part
  is kept), and a momentum fallback that traded whenever Chronos was
  missing. The fallback here is the health gate, which is off until it has
  a record.
* Chronos-3-mini is not installed in this environment. The first live paper
  loop has to record 14 holds before a leg can turn on. That is the
  intended cold start.
