# Kalshi Fast-Trading Research Brief

Updated 2026-11-29

## Objective

Test whether short-horizon Kalshi trading can produce positive net returns after fees, delayed observation, spread, and realistic exit prices.

The research modules (`kalshi_tracker`, `kalshi_live`, `kalshi_markout`, `kalshi_markout_ws`) are read-only. They record public trades, quotes, and markouts. They do not place, cancel, or query orders.

Order placement lives in `volcast.kalshi_client`. It is dry-run unless constructed with `dry_run=False`. See `docs/KALSHI_CLIENT.md`. The research flow described below is unchanged and still does not place orders.

## Current data sources

- Kalshi public recent-trades REST endpoint
- Optional Kalshi authenticated WebSocket trade channel
- Kalshi market snapshots
- Manually imported Kalshi Social leaderboard observations
- `fasttrade` market-microstructure simulations and live read-only research

## What public Kalshi data contains

Public trade messages provide the market ticker, side, price, contract quantity, and timestamp. They do not identify the trader. Public data therefore cannot establish that a trade came from a profitable leaderboard trader.

Kalshi Social leaderboard results and visible trader activity are separate from the public trade feed. Leaderboard profit can include open positions and can differ from realized account statements.

## Current paper strategy

The prior automatic strategy copied qualifying anonymous public trades and closed them after a selected holding period.

Risk controls include the following.

- Simulated bankroll of $1,000
- Maximum position cost of $10
- Maximum combined open exposure of $50
- One open position per market and side
- Duplicate trade-ID rejection
- Fresh-trade filtering after the test starts
- Rejection of trades older than 15 seconds
- Estimated entry and exit fees
- Paper-only storage in the browser

The clean-test version starts a new observation window and ignores historical trades already present in the feed.

## Observed result

The earlier sample contained 20 closed trades and approximately **-$11 net P&L**. That sample was contaminated by earlier versions of the paper logic, so it should not be used to select a holding period.

The user reports that the one-minute trades are losing money. This is consistent with the system’s expected weaknesses, but a clean sample is needed before comparing holding periods.

The clean experiment reports results for:

- 30 seconds
- 1 minute
- 5 minutes
- 15 minutes

It reports closed-trade count, net P&L, average pace per hour, win rate, fees paid, average trade result, and open exposure.

## Fee model

Kalshi’s general fee formula is approximately:

```text
fee = round up(0.07 × contracts × price × (1 − price))
```

Both entry and exit fees matter for a fast round trip. A small price movement can be directionally correct and still lose money after costs.

## Execution flaws in the earlier system

- It used recent trade prices as entries and exits rather than executable asks and bids.
- It polled the live feed every five seconds in the browser.
- The REST fallback returns a recent batch, which can contain trades from before the user started testing.
- Trade size was treated as a signal without knowing whether the trader was opening, closing, hedging, or rebalancing.
- The feed does not identify successful traders.
- The system did not model queue position or actual fill probability.
- The old journal mixed results from different logic versions.
- Short holding periods amplify spread and fee costs.

## Findings from `fasttrade`

The local `fasttrade` research found the following.

- Public prediction-market spreads can look positive before execution costs.
- Kalshi maker fees can be zero in some markets, but the best displayed price may have a large queue ahead of a new order.
- A small order can sit behind substantial resting quantity.
- Crypto market-making tests showed adverse selection and negative net results before optimistic assumptions were removed.
- Network delay, queue position, and markout matter more than local code speed.
- Fast trading is a market-microstructure problem, not simply a matter of reacting quickly.

## Main hypothesis to test next

Blindly following large anonymous trades is probably not profitable after fees and delayed entry.

A better experiment would test delayed confirmation.

1. Observe a new trade after the test starts.
2. Record the quote and trade price at observation time.
3. Wait for two or three subsequent updates.
4. Enter only if price movement confirms the original direction.
5. Simulate buying at the ask and selling at the bid.
6. Reject trades when the expected move does not cover both fees and spread.
7. Compare the result with a no-trade control group and random-entry control group.

## Required evaluation metrics

Every clean experiment should record the following.

- Gross P&L
- Entry fees
- Exit fees
- Spread cost
- Slippage
- Net P&L
- Average P&L per trade
- Median P&L per trade
- Win rate
- Profit factor
- Maximum drawdown
- Number of trades
- Exposure time
- P&L per hour
- Results by market category
- Results by contract price range
- Results by trade size
- Results by holding period

P&L per hour should be treated as a comparison statistic. It is not a forecast of sustainable hourly income.

## Decision rules

- Do not use real funds while the clean experiment is negative.
- Do not select a holding period from fewer than 50–100 closed trades.
- Require positive net P&L in a holdout period.
- Require results to remain positive after replacing last-trade exits with executable bid exits.
- Stop the experiment if drawdown exceeds the predefined paper-risk limit.
- Keep leaderboard observations separate from anonymous market-flow observations.

## Questions for independent AI review

Please critique this system and answer these questions.

1. What market inefficiency could produce a repeatable edge after Kalshi fees and spread?
2. Is anonymous trade-flow following theoretically capable of producing positive expected value?
3. What sample size is appropriate for comparing 30-second, 1-minute, 5-minute, and 15-minute holds?
4. Which entry signal should be tested next?
5. How should executable entry and exit prices be modeled from Kalshi order books?
6. How should queue position and partial fills be modeled?
7. What controls are needed to prevent look-ahead bias and stale-trade bias?
8. What result would justify continuing the experiment?
9. What result would justify stopping it?
10. How can the strategy distinguish opening trades from closing or hedging trades when trader identity is unavailable?

## Independent AI review

A separate Chatbox AI review agreed that the brief is directionally correct and identified the following priority changes.

### Replace the copy-trading framing

Kalshi’s public tape is anonymous and cannot be linked to leaderboard identities. The system is measuring anonymous aggressive-flow momentum, not copy trading. Leaderboard data should remain contextual research only because it cannot identify the source of a public print.

### Measure the cost hurdle first

Near a 50¢ contract, a 20-contract taker round trip can incur approximately 1.75¢ of fee per leg plus about 1¢ of spread. The favorable move required to break even is therefore about 4.5¢ before additional slippage. A one-minute move of 0–1¢ cannot overcome that hurdle.

The first measurement should be the distribution of absolute mid-price changes over 60 seconds across intended markets. If the upper tail rarely reaches the round-trip cost, the fast taker strategy is structurally unsuitable.

### Run an aggressor markout study

For every public print, record the market, exchange timestamp, taker side, price, size, and mid-price immediately before the print. Measure signed mid-price markout at 15 seconds, 30 seconds, 60 seconds, 5 minutes, and 15 minutes.

Positive markout would show that aggressive flow contains short-horizon information. Negative markout would support testing a passive fade strategy. A zero markout would stop the flow-following strategy before more execution engineering.

### Upgrade execution modeling only after signal evidence

Use order-book snapshots and deltas with sequence-gap detection. Derive asks from the reciprocal YES/NO book relationship where appropriate. Simulate ladder-walked executable VWAPs with partial fills. Evaluate decisions at 0ms, 250ms, and 1s latency. Treat missing levels as unfilled.

Maker simulations should report pessimistic, neutral, and optimistic queue policies because public data cannot reveal exact queue position. A strategy should survive the pessimistic policy before being considered viable.

### Add controls

The experiment should include random-entry and label-shuffle controls, cluster-robust analysis by market and five-minute bucket, exchange-timestamp staleness filtering, feed-gap exclusion, trade deduplication, expiry-window exclusion, and code/config version stamps.

### Proposed stop rules

Continue only if gross markout is positive with cluster-robust evidence, clears realistic costs in at least two market categories, remains positive using executable prices, survives removal of the best 10% of trades, and works out of sample.

Stop if gross markout is approximately zero or negative, executable-price P&L eliminates the apparent edge, or the strategy fails pessimistic queue assumptions.

### Additional hypotheses

Potentially more credible strategies include cross-venue relative value, passive liquidity provision with measured adverse selection, calibration bias held toward settlement, and settlement-rule research. These require event or probability insight and do not depend on reacting faster to anonymous prints.

### Review source

This section was added from an independent Chatbox AI review supplied on 2026-11-29. The review credited Chatbox AI and Claude Opus 5.5. It is an external critique for research planning, not verified trading evidence.

