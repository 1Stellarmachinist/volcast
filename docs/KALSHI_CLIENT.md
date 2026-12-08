# Kalshi trading client

`volcast.kalshi_client` is the import surface for a Hummingbot V2 controller.
The research modules do not place orders:

| Module | What it does |
|---|---|
| `volcast.kalshi_tracker` | Public REST snapshots, local SQLite, leaderboard import |
| `volcast.kalshi_live` | Read-only trade WebSocket, public REST fallback |
| `volcast.kalshi_markout` | Public-trade markout study |
| `volcast.kalshi_markout_ws` | Authenticated WebSocket markout study, still read-only |
| `volcast.venues` | Public series screen for weak counterparties |
| `volcast.kalshi_client` | Authenticated orders, cancels, positions, fills, balance |

`kalshi_live.auth_headers(key_id, pem)` is unchanged. It now delegates to
`volcast.kalshi_auth.sign_request`, which is also what the trading client uses.

## Import

```python
from volcast.kalshi_client import (
    DEMO_BASE,
    KalshiClient,
    KalshiCredentials,
    OrderRequest,
    PROD_BASE,
)

paper = KalshiClient()  # dry-run. No keys required. No network.
live = KalshiClient(KalshiCredentials.from_env(), dry_run=False)
demo = KalshiClient(KalshiCredentials.from_env(), dry_run=False, base_url=DEMO_BASE)
```

`import volcast` (and therefore `import volcast.kalshi_client`) loads pandas,
because `volcast/__init__.py` imports the research forecast. The client module
itself does not import pandas, numpy, or chronos. Live signing needs
`cryptography`, which is a base dependency.

Keys, from `.env.example` and from the names the API and the markout collector
already use:

* `VOLCAST_KALSHI_API_KEY`
* `VOLCAST_KALSHI_PRIVATE_KEY_PATH`

Setting those variables does not enable live orders. `dry_run` defaults to
`True` and must be a real boolean.

## Methods

| Method | Live route | Dry-run |
|---|---|---|
| `place_order(OrderRequest) -> Order` | `POST /trade-api/v2/portfolio/events/orders` | Acks a resting order in memory |
| `cancel_order(order_id) -> CancelResult` | `DELETE /trade-api/v2/portfolio/events/orders/{order_id}` | Cancels that paper order |
| `open_orders(ticker=None) -> list[Order]` | `GET /trade-api/v2/portfolio/orders?status=resting` | Resting paper orders |
| `positions(ticker=None) -> list[Position]` | `GET /trade-api/v2/portfolio/positions` | `[]` (no fill simulator) |
| `fills(ticker=None, limit=100) -> list[Fill]` | `GET /trade-api/v2/portfolio/fills` | `[]` |
| `balance() -> Balance` | `GET /trade-api/v2/portfolio/balance` | `paper_balance` (default $1000), portfolio value 0 |

Writes go to the V2 order API (`bid` / `ask`, fixed-point dollar price,
fixed-point contract count). The legacy `/portfolio/orders` write routes
return 410 Gone. Reads are still the portfolio routes. List responses are
followed by `cursor` for at most 20 pages.

`OrderRequest.side` is the YES book: `bid` buys YES, `ask` sells YES.
`price` is the YES price in dollars, on a 0.0001 grid, strictly between 0
and 1. `count` is on a 0.01 grid. `reduce_only` requires
`immediate_or_cancel`. `expiration_time` is only valid with
`good_till_canceled`. A `client_order_id` is generated when omitted and is
reused if a 429 is retried.

`Balance.available` and `Balance.portfolio_value` are dollars. The wire
values are integer cents. A non-integer balance field is an error, not a
guess, because Kalshi has renamed money fields before.

`Position.contracts` is `position_fp`: positive YES, negative NO.

## Auth and rate limits

Each live request is signed as `timestamp_ms + METHOD + path`. The path
includes `/trade-api/v2` and excludes the query string. RSA keys use
RSA-PSS SHA-256. Ed25519 keys sign the raw message. The PEM decides which.

HTTP 429 is retried (`max_retries`, default 3) using `Retry-After` when it
is a number of seconds, otherwise a short backoff. The wait is capped at
30 seconds. 429 means the request was rejected, so a retried place uses the
same body and the same `client_order_id`. Connection failures and HTTP 5xx
are retried for GET only.

HTTP 401 raises `KalshiAuthError`. Anything else raises `KalshiRequestError`
with the HTTP status and the Kalshi `code` / `message` when the body is JSON.

## Not part of the contract

`transport`, `sleeper`, and `clock_ms` on the constructor are test hooks.
`volcast.kalshi_auth.sign_request` is shared with the WebSocket helper; call
it only if you are signing a request the client does not already send.

## Perpetual futures

Event-contract orders and perp orders are different routes. `OrderRequest`
still rejects a price outside `(0, 1)`. A Kalshi crypto perp is priced in
dollars per contract (`KXBTCPERP` is 0.0001 BTC, so the price is near
$4–$5, not the coin price, and not a probability).

```python
from volcast.kalshi_perp import KalshiPerpClient, KalshiPerpData, PerpOrderRequest

paper = KalshiPerpClient()  # no network
live = KalshiPerpClient(KalshiCredentials.from_env(), dry_run=False, allow_live=True)
data = KalshiPerpData()  # unauthenticated GETs only
```

`allow_live=True` without `dry_run=False` does nothing. `dry_run=False`
without `allow_live=True` raises. Credentials do not flip either flag.

| Method | Live route | Dry-run |
|---|---|---|
| `place_order(PerpOrderRequest)` | `POST /trade-api/v2/margin/orders` | In-memory ack |
| `cancel_order` | `DELETE /trade-api/v2/margin/orders/{order_id}` | Cancels that paper order |
| `open_orders` | `GET /trade-api/v2/margin/orders?status=resting` | Resting paper orders |
| `positions` | `GET /trade-api/v2/margin/positions` | `[]` |
| `risk` | `GET /trade-api/v2/margin/risk` | Empty, leverage null |
| `balance` | `GET /trade-api/v2/margin/balance` | Paper equity on subaccount 0 |
| `fills` | not mapped | Raises. Does not call the event fills route |

`KalshiPerpData` reads `GET /margin/markets`, `GET /margin/markets/{ticker}`,
`GET /margin/markets/{ticker}/candlesticks` (periods 1, 60, 1440 only),
`GET /margin/funding_rates/historical`, and `GET /margin/funding_rates/estimate`.
It does not send an API key.

Position `roe` from Kalshi is a percentage and is null on a portfolio-margined
position. `PerpPosition.roe_fraction` divides by 100. The DSL keeps its own
fraction, `side_sign * (mark / entry - 1) * leverage`, because a null Kalshi
ROE cannot drive the stop.

Leverage is not on the position row. `risk()` reads `position_leverage` from
`GET /margin/risk`. Three public mark fields are stored under their API names:
`reference_price`, `settlement_mark_price`, `liquidation_mark_price`. The
market payload does not label `reference_price` as the index. The BTC help
page says the index is CF Benchmarks BRTI.

`reduce_only` on a perp may be `immediate_or_cancel` or `fill_or_kill`. The
event client still requires immediate-or-cancel only.

A changelog line schedules crypto decimal order entry for 2026-12-17. That
line is the rollout, not the product launch: 19 crypto perps were already
active on the public markets list on 2026-12-08. This client already sends
the fixed-point dollar string the current create-order schema requires.
Re-read the rollout before relying on the wire format after that date.
