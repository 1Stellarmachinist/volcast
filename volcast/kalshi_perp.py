"""Kalshi perpetual-futures (margin) client.

Event contracts stay on ``volcast.kalshi_client.KalshiClient``. That client's
``OrderRequest`` rejects a price outside (0, 1), which is a YES probability.
A perp price is dollars per contract and is not a probability: ``KXBTCPERP``
is 0.0001 BTC, so the contract trades near the coin price times 0.0001
(about 4.7 when BTC is near 47,000), and ``KXADAPERP`` trades below 1.
Sending either order to ``/portfolio/events/orders`` is the wrong product.

Live orders require both ``dry_run=False`` and ``allow_live=True``. Either
flag alone stays paper. Credentials in the environment do not flip either
flag. Dry-run acknowledges orders in memory and does not call the transport.

Public market data lives on ``KalshiPerpData``. It sends unauthenticated
GETs only. Tests pass a fake transport. This module does not call the
network at import time.

Paths, from the margin REST docs (``/trade-api/v2`` prefix omitted)::

    GET    /margin/markets
    GET    /margin/markets/{ticker}
    GET    /margin/markets/{ticker}/candlesticks
    GET    /margin/funding_rates/historical
    GET    /margin/funding_rates/estimate
    POST   /margin/orders
    DELETE /margin/orders/{order_id}
    GET    /margin/orders
    GET    /margin/positions
    GET    /margin/risk
    GET    /margin/balance

``GET /margin/fills`` is not mapped. Calling ``fills`` raises rather than
falling through to the event-contract fills route.

Candlesticks accept period_interval 1, 60, or 1440 minutes. There is no
15-minute perp candle.

``reference_price``, ``settlement_mark_price``, and ``liquidation_mark_price``
are stored as the API returns them. The field name ``reference_price`` is
not documented as the word "index" on the market payload; the BTC help
page says the index is CF Benchmarks BRTI. Position ROE from
``GET /margin/positions`` is a percentage (``unrealized_pnl / margin_used *
100``) and is null when the position is portfolio-margined. The DSL uses a
fraction. ``roe_fraction`` divides by 100 when the value is present.

A changelog line says crypto decimal order entry is scheduled for
2026-12-17. The create-order schema already requires a fixed-point dollar
string, which is what this client sends. Re-read that rollout before
relying on it past that date.

The changelog's "crypto perps are scheduled for December 17" sentence is
about that decimal-order-entry rollout, not about the product existing.
On 2026-12-08 the public markets list already contained 19 active crypto
perps.
"""

from __future__ import annotations

import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .kalshi_client import (
    _CLIENT_ID,
    API_PREFIX,
    DEMO_BASE,
    PROD_BASE,
    HttpResponse,
    KalshiAuthError,
    KalshiClient,
    KalshiCredentials,
    KalshiRateLimitError,
    KalshiRequestError,
    _decode,
    _error_text,
    _fp,
    _on_grid,
    _optional_int,
    _optional_str,
    _retry_after,
    _UrllibTransport,
)

_SIDES = {"bid", "ask"}
_TIF = {"fill_or_kill", "good_till_canceled", "immediate_or_cancel"}
_STP = {"taker_at_cross", "maker"}
_CANDLE_PERIODS = {1, 60, 1440}
_RETRY_CAP_S = 30.0


@dataclass(frozen=True)
class PricePoint:
    """A marked price and the exchange timestamp, when the payload has one."""

    price: float | None
    ts_ms: int | None


@dataclass(frozen=True)
class PerpMarket:
    ticker: str
    title: str
    status: str
    asset_class: str
    contract_size: float
    underlying_multiplier: float
    tick_size: float
    last_price: float | None
    bid: float | None
    ask: float | None
    volume_24h_notional: float | None
    open_interest_notional: float | None
    leverage_estimate: float | None
    funding_cap: float | None
    funding_deadband: float | None
    reference_price: PricePoint
    settlement_mark_price: PricePoint
    liquidation_mark_price: PricePoint
    fractional_trading: bool | None
    market_id: str | None


@dataclass(frozen=True)
class PerpCandle:
    end_ts: int
    open: float
    high: float
    low: float
    close: float
    volume_contracts: float
    volume_notional: float
    open_interest_contracts: float


@dataclass(frozen=True)
class FundingPrint:
    ticker: str
    funding_time: str
    funding_rate: float
    mark_price: float


@dataclass(frozen=True)
class FundingEstimate:
    ticker: str | None
    funding_rate: float | None
    mark_price: float | None
    next_funding_time: str
    premium_index: float | None


@dataclass(frozen=True)
class PerpOrderRequest:
    """One margin order. ``price`` is dollars per contract, not a YES probability.

    ``bid`` buys the contract, ``ask`` sells it. ``reduce_only`` is legal
    with ``immediate_or_cancel`` or ``fill_or_kill``. The event-contract
    client only allows immediate-or-cancel; that rule is not applied here.
    """

    ticker: str
    side: str
    count: float
    price: float
    time_in_force: str = "good_till_canceled"
    self_trade_prevention_type: str = "taker_at_cross"
    client_order_id: str | None = None
    post_only: bool = False
    reduce_only: bool = False
    expiration_time: int | None = None
    subaccount: int | None = None
    market_version: int | None = None
    cancel_order_on_pause: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.ticker, str) or not self.ticker.strip():
            raise ValueError("ticker is required")
        if self.side not in _SIDES:
            raise ValueError("side must be 'bid' or 'ask'")
        if self.time_in_force not in _TIF:
            raise ValueError("time_in_force must be fill_or_kill, good_till_canceled, or immediate_or_cancel")
        if self.self_trade_prevention_type not in _STP:
            raise ValueError("self_trade_prevention_type must be taker_at_cross or maker")
        if not _on_grid(self.count, 2) or self.count <= 0:
            raise ValueError("count must be a positive multiple of 0.01")
        if not _on_grid(self.price, 4) or self.price <= 0:
            raise ValueError("price must be a positive multiple of 0.0001 dollars per contract")
        if self.client_order_id is not None and _CLIENT_ID.fullmatch(self.client_order_id) is None:
            raise ValueError("client_order_id must be 1-64 characters from letters, digits and _-:+/= ")
        for name in ("post_only", "reduce_only", "cancel_order_on_pause"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if self.reduce_only and self.time_in_force not in {"immediate_or_cancel", "fill_or_kill"}:
            raise ValueError("reduce_only orders must be immediate_or_cancel or fill_or_kill")
        if self.expiration_time is not None:
            if isinstance(self.expiration_time, bool) or not isinstance(self.expiration_time, int):
                raise ValueError("expiration_time must be a unix timestamp in seconds")
            if self.expiration_time <= 0:
                raise ValueError("expiration_time must be a unix timestamp in seconds")
            if self.time_in_force != "good_till_canceled":
                raise ValueError("expiration_time is only valid with good_till_canceled")
        if self.subaccount is not None:
            if isinstance(self.subaccount, bool) or not isinstance(self.subaccount, int) or self.subaccount < 0:
                raise ValueError("subaccount must be an integer >= 0")
        if self.market_version is not None:
            if isinstance(self.market_version, bool) or not isinstance(self.market_version, int):
                raise ValueError("market_version must be an integer")
            if self.market_version < 0:
                raise ValueError("market_version must be >= 0")


@dataclass(frozen=True)
class PerpOrder:
    order_id: str
    client_order_id: str | None
    ticker: str
    side: str
    status: str
    price: float
    initial_count: float
    fill_count: float
    remaining_count: float
    average_fee_paid: float | None
    dry_run: bool


@dataclass(frozen=True)
class PerpCancel:
    order_id: str
    client_order_id: str | None
    reduced_by: float
    dry_run: bool


@dataclass(frozen=True)
class PerpPosition:
    ticker: str
    subaccount: int
    subaccount_type: str
    contracts: float
    entry_price: float
    unrealized_pnl: float
    fees: float
    margin_used: float | None
    roe_percent: float | None
    is_portfolio: bool

    @property
    def roe_fraction(self) -> float | None:
        """DSL-sized ROE. Kalshi's ``roe`` is already multiplied by 100."""
        if self.roe_percent is None:
            return None
        return self.roe_percent / 100.0


@dataclass(frozen=True)
class PerpRiskPosition:
    ticker: str
    subaccount: int
    subaccount_type: str
    contracts: float
    mark_price: float
    position_notional: float
    is_portfolio: bool
    position_leverage: float | None
    maintenance_margin: float | None
    estimated_liquidation_price: float | None


@dataclass(frozen=True)
class PerpRisk:
    account_leverage: float | None
    total_position_notional: float
    total_maintenance_margin: float
    positions: tuple[PerpRiskPosition, ...]
    dry_run: bool


@dataclass(frozen=True)
class PerpSubaccount:
    subaccount: int
    subaccount_type: str
    position_value: float
    account_equity: float
    maintenance_margin: float
    initial_margin: float
    available_balance: float


@dataclass(frozen=True)
class PerpBalance:
    subaccounts: tuple[PerpSubaccount, ...]
    settled_funds: float | None
    dry_run: bool


class KalshiPerpData:
    """Unauthenticated margin market data. No API key is read or sent."""

    def __init__(
        self,
        *,
        base_url: str = PROD_BASE,
        timeout: float = 20.0,
        max_retries: int = 3,
        transport: object | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if "/trade-api/" in base_url:
            raise ValueError("base_url is the origin (see PROD_BASE), not the /trade-api/v2 prefix")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be an integer >= 0")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self._transport = transport if transport is not None else _UrllibTransport()
        self._sleeper = sleeper

    def list_markets(self, *, status: str | None = "active", tickers: tuple[str, ...] | None = None) -> list[PerpMarket]:
        query: dict[str, Any] = {}
        if status:
            query["status"] = status
        if tickers:
            query["tickers"] = ",".join(tickers)
        payload = self._json("GET", "/margin/markets", query=query)
        rows = payload.get("markets") or []
        if not isinstance(rows, list):
            raise KalshiRequestError("margin markets response has no markets list")
        return [_market(row) for row in rows if isinstance(row, dict)]

    def get_market(self, ticker: str) -> PerpMarket:
        _ticker(ticker)
        payload = self._json("GET", f"/margin/markets/{urllib.parse.quote(ticker, safe='')}")
        row = payload.get("market", payload)
        if not isinstance(row, dict):
            raise KalshiRequestError("margin market response is not an object")
        return _market(row)

    def candlesticks(
        self,
        ticker: str,
        *,
        start_ts: int,
        end_ts: int,
        period_interval: int,
    ) -> list[PerpCandle]:
        _ticker(ticker)
        if period_interval not in _CANDLE_PERIODS:
            raise ValueError("period_interval must be 1, 60, or 1440; Kalshi does not serve 15-minute perp candles")
        if isinstance(start_ts, bool) or isinstance(end_ts, bool):
            raise ValueError("start_ts and end_ts must be unix seconds")
        if not isinstance(start_ts, int) or not isinstance(end_ts, int) or end_ts < start_ts:
            raise ValueError("start_ts and end_ts must be unix seconds with end_ts >= start_ts")
        payload = self._json(
            "GET",
            f"/margin/markets/{urllib.parse.quote(ticker, safe='')}/candlesticks",
            query={"start_ts": start_ts, "end_ts": end_ts, "period_interval": period_interval},
        )
        rows = payload.get("candlesticks") or []
        if not isinstance(rows, list):
            raise KalshiRequestError("candlesticks response is not a list")
        out: list[PerpCandle] = []
        for row in rows:
            if isinstance(row, dict):
                candle = _candle(row)
                if candle is not None:
                    out.append(candle)
        out.sort(key=lambda c: c.end_ts)
        return out

    def funding_history(
        self,
        ticker: str | None = None,
        *,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> list[FundingPrint]:
        query: dict[str, Any] = {}
        if ticker:
            query["ticker"] = ticker
        if start_ts is not None:
            query["start_ts"] = start_ts
        if end_ts is not None:
            query["end_ts"] = end_ts
        payload = self._json("GET", "/margin/funding_rates/historical", query=query)
        rows = payload.get("funding_rates") or []
        if not isinstance(rows, list):
            raise KalshiRequestError("funding history response is not a list")
        prints = [_funding(row) for row in rows if isinstance(row, dict)]
        prints.sort(key=lambda row: row.funding_time)
        return prints

    def funding_estimate(self, ticker: str) -> FundingEstimate:
        _ticker(ticker)
        payload = self._json("GET", "/margin/funding_rates/estimate", query={"ticker": ticker})
        return _estimate(payload, ticker)

    def _json(self, method: str, path: str, query: dict[str, Any] | None = None) -> dict[str, Any]:
        if method != "GET":
            raise KalshiRequestError("KalshiPerpData only sends unauthenticated GETs")
        last_status: int | None = None
        last_body = b""
        for attempt in range(self.max_retries + 1):
            try:
                response = self._send(path, query)
            except OSError as exc:
                if attempt == self.max_retries:
                    raise KalshiRequestError(f"GET {path} failed: {exc}") from exc
                self._sleeper(min(_RETRY_CAP_S, 0.25 * (2**attempt)))
                continue
            if response.status == 200:
                return _decode(response.body, path)
            retryable = response.status == 429 or response.status >= 500
            if retryable and attempt < self.max_retries:
                last_status = response.status
                last_body = response.body
                self._sleeper(_retry_after(response.headers, attempt))
                continue
            if response.status == 429:
                raise KalshiRateLimitError(_error_text(response.status, response.body))
            raise KalshiRequestError(_error_text(response.status, response.body), status=response.status)
        raise KalshiRequestError(_error_text(last_status or 0, last_body), status=last_status)

    def _send(self, path: str, query: dict[str, Any] | None) -> HttpResponse:
        url = self.base_url + API_PREFIX + path
        if query:
            clean = {k: v for k, v in query.items() if v is not None}
            url = url + "?" + urllib.parse.urlencode(clean)
        headers = {"Accept": "application/json", "User-Agent": "volcast-kalshi-perp/0.1"}
        return self._transport.send("GET", url, headers, None, self.timeout)


class KalshiPerpClient(KalshiClient):
    """Margin orders, positions, risk, and balance.

    ``dry_run=True`` (the default) never touches the network. A live client
    also needs ``allow_live=True``. Public candles and funding are
    ``KalshiPerpData``, not this class, so a paper order cannot accidentally
    become a signed read.
    """

    def __init__(
        self,
        credentials: KalshiCredentials | None = None,
        *,
        dry_run: bool = True,
        allow_live: bool = False,
        **kwargs: Any,
    ) -> None:
        if not isinstance(allow_live, bool):
            raise TypeError("allow_live must be a bool")
        if dry_run is False and allow_live is not True:
            raise KalshiAuthError(
                "live perp orders require dry_run=False and allow_live=True. "
                "Dry-run is the default. Credentials do not turn it off."
            )
        super().__init__(credentials, dry_run=dry_run, **kwargs)
        self.allow_live = allow_live
        self._perp_orders: dict[str, PerpOrder] = {}
        self._perp_seq = 0

    def place_order(self, request: PerpOrderRequest) -> PerpOrder:  # type: ignore[override]
        if not isinstance(request, PerpOrderRequest):
            raise TypeError(
                "KalshiPerpClient.place_order takes a PerpOrderRequest. "
                "Event contracts use KalshiClient and OrderRequest."
            )
        if request.client_order_id is None:
            request = replace(request, client_order_id=str(uuid.uuid4()))
        if self.dry_run:
            return self._paper_place(request)
        payload = self._json("POST", "/margin/orders", _wire(request))
        return _order_from_create(request, payload, dry_run=False)

    def cancel_order(self, order_id: str) -> PerpCancel:  # type: ignore[override]
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("order_id is required")
        if self.dry_run:
            return self._paper_cancel(order_id)
        quoted = urllib.parse.quote(order_id, safe="")
        payload = self._json("DELETE", f"/margin/orders/{quoted}")
        return PerpCancel(
            order_id=str(payload.get("order_id") or order_id),
            client_order_id=_optional_str(payload.get("client_order_id")),
            reduced_by=_fp(payload.get("reduced_by"), "reduced_by"),
            dry_run=False,
        )

    def open_orders(self, ticker: str | None = None) -> list[PerpOrder]:  # type: ignore[override]
        if self.dry_run:
            return [
                order
                for order in self._perp_orders.values()
                if order.status == "resting" and (ticker is None or order.ticker == ticker)
            ]
        query: dict[str, Any] = {"status": "resting", "limit": 200}
        if ticker:
            query["ticker"] = ticker
        rows = self._pages("GET", "/margin/orders", query, "orders")
        return [_order_from_row(row) for row in rows]

    def positions(self, ticker: str | None = None) -> list[PerpPosition]:  # type: ignore[override]
        if self.dry_run:
            return []
        query: dict[str, Any] = {}
        if ticker:
            query["ticker"] = ticker
        payload = self._json("GET", "/margin/positions", query=query)
        rows = payload.get("positions") or []
        if not isinstance(rows, list):
            raise KalshiRequestError("margin positions response is not a list")
        return [_position(row) for row in rows if isinstance(row, dict)]

    def risk(self) -> PerpRisk:
        if self.dry_run:
            return PerpRisk(
                account_leverage=None,
                total_position_notional=0.0,
                total_maintenance_margin=0.0,
                positions=(),
                dry_run=True,
            )
        payload = self._json("GET", "/margin/risk")
        rows = payload.get("positions") or []
        if not isinstance(rows, list):
            raise KalshiRequestError("margin risk response positions is not a list")
        return PerpRisk(
            account_leverage=_optional_number(payload.get("account_leverage")),
            total_position_notional=_fp(payload.get("total_position_notional"), "total_position_notional"),
            total_maintenance_margin=_fp(payload.get("total_maintenance_margin"), "total_maintenance_margin"),
            positions=tuple(_risk_position(row) for row in rows if isinstance(row, dict)),
            dry_run=False,
        )

    def balance(self, *, compute_available: bool = False) -> PerpBalance:  # type: ignore[override]
        if self.dry_run:
            paper = PerpSubaccount(
                subaccount=0,
                subaccount_type="cross",
                position_value=0.0,
                account_equity=self.paper_balance,
                maintenance_margin=0.0,
                initial_margin=0.0,
                available_balance=self.paper_balance,
            )
            return PerpBalance(subaccounts=(paper,), settled_funds=None, dry_run=True)
        query = {"compute_available_balance": "true"} if compute_available else None
        payload = self._json("GET", "/margin/balance", query=query)
        rows = payload.get("subaccount_balances") or []
        if not isinstance(rows, list):
            raise KalshiRequestError("margin balance response has no subaccount_balances")
        settled = payload.get("settled_funds")
        return PerpBalance(
            subaccounts=tuple(_subaccount(row) for row in rows if isinstance(row, dict)),
            settled_funds=None if settled in (None, "") else _fp(settled, "settled_funds"),
            dry_run=False,
        )

    def fills(self, *args: Any, **kwargs: Any) -> list[Any]:  # type: ignore[override]
        raise KalshiRequestError(
            "KalshiPerpClient does not map GET /margin/fills. "
            "It will not call the event-contract fills route."
        )

    def _paper_place(self, request: PerpOrderRequest) -> PerpOrder:
        self._perp_seq += 1
        order = PerpOrder(
            order_id=f"paper-perp-{self._perp_seq}",
            client_order_id=request.client_order_id,
            ticker=request.ticker,
            side=request.side,
            status="resting",
            price=float(request.price),
            initial_count=float(request.count),
            fill_count=0.0,
            remaining_count=float(request.count),
            average_fee_paid=None,
            dry_run=True,
        )
        self._perp_orders[order.order_id] = order
        return order

    def _paper_cancel(self, order_id: str) -> PerpCancel:
        order = self._perp_orders.get(order_id)
        if order is None or order.status != "resting":
            raise KalshiRequestError(f"order not open: {order_id}", status=404)
        self._perp_orders[order_id] = replace(order, status="canceled", remaining_count=0.0)
        return PerpCancel(
            order_id=order.order_id,
            client_order_id=order.client_order_id,
            reduced_by=order.remaining_count,
            dry_run=True,
        )


def _wire(request: PerpOrderRequest) -> dict[str, Any]:
    body: dict[str, Any] = {
        "ticker": request.ticker,
        "client_order_id": request.client_order_id,
        "side": request.side,
        "count": f"{request.count:.2f}",
        "price": f"{request.price:.4f}",
        "time_in_force": request.time_in_force,
        "self_trade_prevention_type": request.self_trade_prevention_type,
        "post_only": request.post_only,
        "reduce_only": request.reduce_only,
        "cancel_order_on_pause": request.cancel_order_on_pause,
    }
    if request.expiration_time is not None:
        body["expiration_time"] = request.expiration_time
    if request.subaccount is not None:
        body["subaccount"] = request.subaccount
    if request.market_version is not None:
        body["market_version"] = request.market_version
    return body


def _order_from_create(request: PerpOrderRequest, payload: Mapping[str, Any], *, dry_run: bool) -> PerpOrder:
    if "order_id" not in payload:
        raise KalshiRequestError("create order response has no order_id")
    fill = _fp(payload.get("fill_count"), "fill_count")
    remaining = _fp(payload.get("remaining_count"), "remaining_count")
    if remaining > 0:
        status = "resting"
    elif fill > 0:
        status = "executed"
    else:
        status = "canceled"
    price = request.price
    if fill > 0 and payload.get("average_fill_price") not in (None, ""):
        price = _fp(payload.get("average_fill_price"), "average_fill_price")
    fee = payload.get("average_fee_paid")
    return PerpOrder(
        order_id=str(payload["order_id"]),
        client_order_id=_optional_str(payload.get("client_order_id")) or request.client_order_id,
        ticker=request.ticker,
        side=request.side,
        status=status,
        price=price,
        initial_count=float(request.count),
        fill_count=fill,
        remaining_count=remaining,
        average_fee_paid=None if fee in (None, "") else _fp(fee, "average_fee_paid"),
        dry_run=dry_run,
    )


def _order_from_row(row: Mapping[str, Any]) -> PerpOrder:
    side = row.get("side") or row.get("book_side")
    if side not in _SIDES:
        raise KalshiRequestError("margin order response has no bid/ask side")
    price = row.get("price")
    if price in (None, ""):
        price = row.get("price_dollars")
    return PerpOrder(
        order_id=_required_str(row, "order_id"),
        client_order_id=_optional_str(row.get("client_order_id")),
        ticker=_required_str(row, "ticker") if row.get("ticker") else _required_str(row, "market_ticker"),
        side=str(side),
        status=_required_str(row, "status"),
        price=_fp(price, "price"),
        initial_count=_first_fp(row, "initial_count", "initial_count_fp", "count"),
        fill_count=_first_fp(row, "fill_count", "fill_count_fp"),
        remaining_count=_first_fp(row, "remaining_count", "remaining_count_fp"),
        average_fee_paid=None,
        dry_run=False,
    )


def _position(row: Mapping[str, Any]) -> PerpPosition:
    margin = row.get("margin_used")
    roe = row.get("roe")
    return PerpPosition(
        ticker=_required_str(row, "market_ticker"),
        subaccount=_required_int(row, "subaccount"),
        subaccount_type=_required_str(row, "subaccount_type"),
        contracts=_fp(row.get("position"), "position"),
        entry_price=_fp(row.get("entry_price"), "entry_price"),
        unrealized_pnl=_fp(row.get("unrealized_pnl"), "unrealized_pnl"),
        fees=_fp(row.get("fees"), "fees"),
        margin_used=None if margin in (None, "") else _fp(margin, "margin_used"),
        roe_percent=None if roe in (None, "") else _optional_number(roe),
        is_portfolio=_required_bool(row, "is_portfolio"),
    )


def _risk_position(row: Mapping[str, Any]) -> PerpRiskPosition:
    return PerpRiskPosition(
        ticker=_required_str(row, "market_ticker"),
        subaccount=_required_int(row, "subaccount"),
        subaccount_type=_required_str(row, "subaccount_type"),
        contracts=_fp(row.get("position"), "position"),
        mark_price=_fp(row.get("mark_price"), "mark_price"),
        position_notional=_fp(row.get("position_notional"), "position_notional"),
        is_portfolio=_required_bool(row, "is_portfolio"),
        position_leverage=_optional_number(row.get("position_leverage")),
        maintenance_margin=_optional_fp(row.get("maintenance_margin_required")),
        estimated_liquidation_price=_optional_fp(row.get("estimated_liquidation_price")),
    )


def _subaccount(row: Mapping[str, Any]) -> PerpSubaccount:
    return PerpSubaccount(
        subaccount=_required_int(row, "subaccount"),
        subaccount_type=_required_str(row, "subaccount_type"),
        position_value=_fp(row.get("position_value"), "position_value"),
        account_equity=_fp(row.get("account_equity"), "account_equity"),
        maintenance_margin=_fp(row.get("maintenance_margin"), "maintenance_margin"),
        initial_margin=_fp(row.get("initial_margin"), "initial_margin"),
        available_balance=_fp(row.get("available_balance"), "available_balance"),
    )


def _market(row: Mapping[str, Any]) -> PerpMarket:
    return PerpMarket(
        ticker=_required_str(row, "ticker"),
        title=str(row.get("title") or ""),
        status=str(row.get("status") or ""),
        asset_class=str(row.get("asset_class") or ""),
        contract_size=_fp(row.get("contract_size"), "contract_size"),
        underlying_multiplier=_fp(row.get("underlying_multiplier") or "1", "underlying_multiplier"),
        tick_size=_fp(row.get("tick_size"), "tick_size"),
        last_price=_optional_fp(row.get("price")),
        bid=_optional_fp(row.get("bid")),
        ask=_optional_fp(row.get("ask")),
        volume_24h_notional=_optional_fp(row.get("volume_24h_notional_value_dollars")),
        open_interest_notional=_optional_fp(row.get("open_interest_notional_value_dollars")),
        leverage_estimate=_optional_number(row.get("leverage_estimate")),
        funding_cap=_optional_number(row.get("funding_cap")),
        funding_deadband=_optional_number(row.get("funding_deadband")),
        reference_price=_price_point(row.get("reference_price")),
        settlement_mark_price=_price_point(row.get("settlement_mark_price")),
        liquidation_mark_price=_price_point(row.get("liquidation_mark_price")),
        fractional_trading=row.get("fractional_trading_enabled") if isinstance(row.get("fractional_trading_enabled"), bool) else None,
        market_id=_optional_str(row.get("market_id")),
    )


def _candle(row: Mapping[str, Any]) -> PerpCandle | None:
    price = row.get("price")
    if not isinstance(price, dict):
        return None
    close = price.get("close")
    if close in (None, ""):
        return None
    end = row.get("end_period_ts")
    if isinstance(end, bool) or not isinstance(end, int):
        raise KalshiRequestError("candlestick missing end_period_ts")
    return PerpCandle(
        end_ts=end,
        open=_fp(price.get("open"), "open"),
        high=_fp(price.get("high"), "high"),
        low=_fp(price.get("low"), "low"),
        close=_fp(close, "close"),
        volume_contracts=_fp(row.get("volume") or "0", "volume"),
        volume_notional=_fp(row.get("volume_notional_value_dollars") or "0", "volume_notional_value_dollars"),
        open_interest_contracts=_fp(row.get("open_interest") or "0", "open_interest"),
    )


def _funding(row: Mapping[str, Any]) -> FundingPrint:
    return FundingPrint(
        ticker=_required_str(row, "market_ticker"),
        funding_time=_required_str(row, "funding_time"),
        funding_rate=_required_rate(row.get("funding_rate")),
        mark_price=_fp(row.get("mark_price"), "mark_price"),
    )


def _estimate(payload: Mapping[str, Any], ticker: str) -> FundingEstimate:
    nxt = payload.get("next_funding_time")
    if not isinstance(nxt, str) or not nxt:
        raise KalshiRequestError("funding estimate has no next_funding_time")
    premium = payload.get("premium_index")
    return FundingEstimate(
        ticker=_optional_str(payload.get("market_ticker")) or ticker,
        funding_rate=_optional_number(payload.get("funding_rate")),
        mark_price=_optional_fp(payload.get("mark_price")),
        next_funding_time=nxt,
        premium_index=None if premium in (None, "") else _optional_number(premium),
    )


def _price_point(value: Any) -> PricePoint:
    if isinstance(value, dict):
        return PricePoint(_optional_fp(value.get("price")), _optional_int(value.get("ts_ms")))
    return PricePoint(_optional_fp(value), None)


def _ticker(ticker: str) -> None:
    if not isinstance(ticker, str) or not ticker.strip():
        raise ValueError("ticker is required")


def _required_str(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise KalshiRequestError(f"response missing {field}")
    return value


def _required_bool(row: Mapping[str, Any], field: str) -> bool:
    value = row.get(field)
    if not isinstance(value, bool):
        raise KalshiRequestError(f"response missing {field}")
    return value


def _required_int(row: Mapping[str, Any], field: str) -> int:
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise KalshiRequestError(f"response missing {field}")
    return value


def _required_rate(value: Any) -> float:
    number = _optional_number(value)
    if number is None:
        raise KalshiRequestError("response missing funding_rate")
    return number


def _optional_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _optional_fp(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return _fp(value, "price")


def _first_fp(row: Mapping[str, Any], *fields: str) -> float:
    for field in fields:
        if row.get(field) not in (None, ""):
            return _fp(row.get(field), field)
    raise KalshiRequestError(f"response missing {' or '.join(fields)}")


__all__ = [
    "DEMO_BASE",
    "PROD_BASE",
    "FundingEstimate",
    "FundingPrint",
    "KalshiPerpClient",
    "KalshiPerpData",
    "PerpBalance",
    "PerpCancel",
    "PerpCandle",
    "PerpMarket",
    "PerpOrder",
    "PerpOrderRequest",
    "PerpPosition",
    "PerpRisk",
    "PerpRiskPosition",
    "PerpSubaccount",
    "PricePoint",
]
