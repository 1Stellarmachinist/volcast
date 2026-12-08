"""Kalshi trading client.

Stable public surface
---------------------
This is the module a Hummingbot V2 controller should import. The methods
below are the contract; the transport, sleeper, and clock arguments exist
so tests can run without the network and are not required in production.

    from volcast.kalshi_client import (
        DEMO_BASE,
        KalshiClient,
        KalshiCredentials,
        OrderRequest,
        PROD_BASE,
    )

    creds = KalshiCredentials.from_env()          # VOLCAST_KALSHI_API_KEY
    paper = KalshiClient()                         # dry-run, the default
    live = KalshiClient(creds, dry_run=False)      # real orders
    demo = KalshiClient(creds, dry_run=False, base_url=DEMO_BASE)

    order = live.place_order(OrderRequest(
        ticker="HIGHNY-24JAN01-T60",
        side="bid",          # bid = buy YES, ask = sell YES
        count=10,
        price=0.56,          # YES price in dollars
    ))
    live.open_orders()
    live.cancel_order(order.order_id)
    live.positions()
    live.fills()
    live.balance()

Dry-run is the default even when credentials are present. Keys in the
environment do not enable live orders. Dry-run acknowledges orders in
memory and does not simulate fills, so ``positions()`` and ``fills()`` are
empty and ``balance()`` returns the configured paper cash.

What this talks to
------------------
Official trade API, RSA-PSS or Ed25519 signed (see ``volcast.kalshi_auth``).

Writes use the V2 order routes. The legacy ``/portfolio/orders`` write
routes were removed and now return 410 Gone:

    POST   /trade-api/v2/portfolio/events/orders
    DELETE /trade-api/v2/portfolio/events/orders/{order_id}

Reads are still the portfolio routes:

    GET /trade-api/v2/portfolio/orders?status=resting
    GET /trade-api/v2/portfolio/positions
    GET /trade-api/v2/portfolio/fills
    GET /trade-api/v2/portfolio/balance

``balance`` and ``portfolio_value`` are integer cents on the wire and
dollars on ``Balance``. A 429 is retried with ``Retry-After`` (capped at
30s) or a short exponential backoff. A 429 is a rejection, so retrying a
place is safe; connection errors are retried for GET only, because a lost
POST response might already have been accepted. ``client_order_id`` is
always sent so the caller can reconcile that case.

The read-only research modules (``kalshi_tracker``, ``kalshi_live``,
``kalshi_markout``, ``kalshi_markout_ws``) do not place orders. This module
does not change their signatures.

Perpetual futures are a different order route and a different price.
``OrderRequest`` still rejects a price outside (0, 1). Use
``volcast.kalshi_perp.KalshiPerpClient`` for margin orders. Live perp
orders need ``dry_run=False`` and ``allow_live=True``.

The package ``__init__`` imports pandas. Importing ``volcast.kalshi_client``
therefore imports pandas, which is already a volcast dependency. This
module itself does not import pandas, numpy, or chronos.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from .kalshi_auth import sign_request

PROD_BASE = "https://external-api.kalshi.com"
DEMO_BASE = "https://external-api.demo.kalshi.co"
API_PREFIX = "/trade-api/v2"

_ORDERS = "/portfolio/events/orders"
_LIST_ORDERS = "/portfolio/orders"
_POSITIONS = "/portfolio/positions"
_FILLS = "/portfolio/fills"
_BALANCE = "/portfolio/balance"

_SIDES = {"bid", "ask"}
_TIF = {"fill_or_kill", "good_till_canceled", "immediate_or_cancel"}
_STP = {"taker_at_cross", "maker"}
_CLIENT_ID = re.compile(r"^[A-Za-z0-9_\-:+/=]{1,64}$")
_OUTCOME_FROM_BOOK = {"bid": "yes", "ask": "no"}
_BOOK_FROM_OUTCOME = {"yes": "bid", "no": "ask"}
_MAX_PAGES = 20
_RETRY_CAP_S = 30.0


class KalshiError(Exception):
    """Base error for the trading client."""


class KalshiAuthError(KalshiError):
    """Missing credentials, or Kalshi rejected the signature (HTTP 401)."""


class KalshiRateLimitError(KalshiError):
    """HTTP 429 persisted after the configured retries."""


class KalshiRequestError(KalshiError):
    """Any other rejected request. ``status`` is the HTTP code when there was one."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


class _UrllibTransport:
    """Default transport. Tests pass their own and never construct this."""

    def send(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return HttpResponse(response.status, _header_map(response.headers), response.read())
        except urllib.error.HTTPError as exc:
            return HttpResponse(exc.code, _header_map(exc.headers), exc.read())


@dataclass(frozen=True)
class KalshiCredentials:
    """API key id plus the PEM private key Kalshi issued for it."""

    key_id: str
    private_key_pem: bytes

    def __repr__(self) -> str:
        return f"KalshiCredentials(key_id={self.key_id!r}, private_key_pem=b'***')"

    @classmethod
    def from_env(cls) -> KalshiCredentials:
        """Read ``VOLCAST_KALSHI_API_KEY`` and ``VOLCAST_KALSHI_PRIVATE_KEY_PATH``.

        Same names as the API settings and the markout collector. A ``.env``
        next to the package is loaded if those variables are not already set.
        Loading keys does not turn off dry-run.
        """
        from .alpaca import load_dotenv

        load_dotenv()
        key_id = _getenv("VOLCAST_KALSHI_API_KEY")
        path = _getenv("VOLCAST_KALSHI_PRIVATE_KEY_PATH")
        if not key_id or not path:
            raise KalshiAuthError(
                "VOLCAST_KALSHI_API_KEY and VOLCAST_KALSHI_PRIVATE_KEY_PATH are not set. "
                "Names and a template are in .env.example. Setting them does not "
                "place live orders; KalshiClient is dry-run unless dry_run=False."
            )
        pem_path = Path(path)
        if not pem_path.is_file():
            raise KalshiAuthError(f"Kalshi private key not found: {pem_path}")
        pem = pem_path.read_bytes()
        if b"PRIVATE KEY" not in pem:
            raise KalshiAuthError("Kalshi private key file does not look like a PEM private key")
        return cls(key_id, pem)


def _getenv(name: str) -> str:
    return os.environ.get(name, "").strip()


@dataclass(frozen=True)
class OrderRequest:
    """One V2 order.

    ``side`` is the YES book: ``bid`` buys YES, ``ask`` sells YES. ``price``
    is the YES price in dollars, strictly between 0 and 1, on a 0.0001 grid.
    ``count`` is contracts, on a 0.01 grid. The market's own tick size is the
    caller's responsibility; this only checks the wire format.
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
        if not _on_grid(self.price, 4) or not 0 < self.price < 1:
            raise ValueError("price must be a multiple of 0.0001 strictly between 0 and 1")
        if self.client_order_id is not None and _CLIENT_ID.fullmatch(self.client_order_id) is None:
            raise ValueError("client_order_id must be 1-64 characters from letters, digits and _-:+/= ")
        if not isinstance(self.post_only, bool) or not isinstance(self.reduce_only, bool):
            raise ValueError("post_only and reduce_only must be bools")
        if self.reduce_only and self.time_in_force != "immediate_or_cancel":
            raise ValueError("reduce_only orders must be immediate_or_cancel")
        if self.expiration_time is not None:
            if isinstance(self.expiration_time, bool) or not isinstance(self.expiration_time, int):
                raise ValueError("expiration_time must be a unix timestamp in seconds")
            if self.expiration_time <= 0:
                raise ValueError("expiration_time must be a unix timestamp in seconds")
            if self.time_in_force != "good_till_canceled":
                raise ValueError("expiration_time is only valid with good_till_canceled")


@dataclass(frozen=True)
class Order:
    order_id: str
    client_order_id: str | None
    ticker: str
    book_side: str
    outcome_side: str
    status: str
    yes_price: float
    initial_count: float
    fill_count: float
    remaining_count: float
    dry_run: bool


@dataclass(frozen=True)
class CancelResult:
    order_id: str
    client_order_id: str | None
    reduced_by: float
    ts_ms: int | None
    dry_run: bool


@dataclass(frozen=True)
class Position:
    """One market position. ``contracts`` is positive for YES and negative for NO."""

    ticker: str
    contracts: float
    market_exposure: float
    realized_pnl: float
    fees_paid: float


@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    ticker: str
    book_side: str
    outcome_side: str
    count: float
    yes_price: float
    fee: float
    is_taker: bool


@dataclass(frozen=True)
class Balance:
    """Dollars. The wire values are integer cents."""

    available: float
    portfolio_value: float
    updated_ts: int | None
    dry_run: bool


class KalshiClient:
    """Authenticated Kalshi orders, positions, fills, and balance.

    ``dry_run=True`` (the default) never touches the network. ``dry_run``
    must be a real bool; the string ``"false"`` is rejected rather than
    treated as live.
    """

    def __init__(
        self,
        credentials: KalshiCredentials | None = None,
        *,
        dry_run: bool = True,
        base_url: str = PROD_BASE,
        timeout: float = 20.0,
        max_retries: int = 3,
        paper_balance: float = 1000.0,
        transport: object | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be a bool")
        if not dry_run and credentials is None:
            raise KalshiAuthError("live trading requires KalshiCredentials; dry_run=True is the default")
        if "/trade-api/" in base_url:
            raise ValueError("base_url is the origin (see PROD_BASE), not the /trade-api/v2 prefix")
        if not _on_grid(paper_balance, 2) or paper_balance < 0:
            raise ValueError("paper_balance must be a non-negative dollar amount on a 0.01 grid")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be an integer >= 0")
        self.credentials = credentials
        self.dry_run = dry_run
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self.paper_balance = float(paper_balance)
        self._transport = transport if transport is not None else _UrllibTransport()
        self._sleeper = sleeper
        self._clock_ms = clock_ms if clock_ms is not None else (lambda: time.time_ns() // 1_000_000)
        self._paper_orders: dict[str, Order] = {}
        self._seq = 0

    def place_order(self, request: OrderRequest) -> Order:
        if request.client_order_id is None:
            request = replace(request, client_order_id=str(uuid.uuid4()))
        if self.dry_run:
            return self._paper_place(request)
        payload = self._json("POST", _ORDERS, _wire(request))
        return _order_from_create(request, payload, dry_run=False)

    def cancel_order(self, order_id: str) -> CancelResult:
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("order_id is required")
        if self.dry_run:
            return self._paper_cancel(order_id)
        quoted = urllib.parse.quote(order_id, safe="")
        payload = self._json("DELETE", f"{_ORDERS}/{quoted}")
        return CancelResult(
            order_id=str(payload.get("order_id") or order_id),
            client_order_id=_optional_str(payload.get("client_order_id")),
            reduced_by=_fp(payload.get("reduced_by"), "reduced_by"),
            ts_ms=_optional_int(payload.get("ts_ms")),
            dry_run=False,
        )

    def open_orders(self, ticker: str | None = None) -> list[Order]:
        if self.dry_run:
            return [
                order
                for order in self._paper_orders.values()
                if order.status == "resting" and (ticker is None or order.ticker == ticker)
            ]
        query: dict[str, Any] = {"status": "resting", "limit": 200}
        if ticker:
            query["ticker"] = ticker
        rows = self._pages("GET", _LIST_ORDERS, query, "orders")
        return [_order_from_rest(row, dry_run=False) for row in rows]

    def positions(self, ticker: str | None = None) -> list[Position]:
        """Market positions. Event-level aggregates are not part of this surface."""
        if self.dry_run:
            return []
        query: dict[str, Any] = {"limit": 200}
        if ticker:
            query["ticker"] = ticker
        rows = self._pages("GET", _POSITIONS, query, "market_positions")
        return [_position(row) for row in rows]

    def fills(self, ticker: str | None = None, limit: int = 100) -> list[Fill]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        if self.dry_run:
            return []
        query: dict[str, Any] = {"limit": min(200, limit)}
        if ticker:
            query["ticker"] = ticker
        rows = self._pages("GET", _FILLS, query, "fills", stop_at=limit)
        return [_fill(row) for row in rows[:limit]]

    def balance(self) -> Balance:
        if self.dry_run:
            return Balance(
                available=self.paper_balance,
                portfolio_value=0.0,
                updated_ts=None,
                dry_run=True,
            )
        payload = self._json("GET", _BALANCE)
        return Balance(
            available=_cents(payload.get("balance"), "balance"),
            portfolio_value=_cents(payload.get("portfolio_value"), "portfolio_value"),
            updated_ts=_optional_int(payload.get("updated_ts")),
            dry_run=False,
        )

    def _paper_place(self, request: OrderRequest) -> Order:
        self._seq += 1
        order = Order(
            order_id=f"paper-{self._seq}",
            client_order_id=request.client_order_id,
            ticker=request.ticker,
            book_side=request.side,
            outcome_side=_OUTCOME_FROM_BOOK[request.side],
            status="resting",
            yes_price=float(request.price),
            initial_count=float(request.count),
            fill_count=0.0,
            remaining_count=float(request.count),
            dry_run=True,
        )
        self._paper_orders[order.order_id] = order
        return order

    def _paper_cancel(self, order_id: str) -> CancelResult:
        order = self._paper_orders.get(order_id)
        if order is None or order.status != "resting":
            raise KalshiRequestError(f"order not open: {order_id}", status=404)
        self._paper_orders[order_id] = replace(order, status="canceled", remaining_count=0.0)
        return CancelResult(
            order_id=order.order_id,
            client_order_id=order.client_order_id,
            reduced_by=order.remaining_count,
            ts_ms=None,
            dry_run=True,
        )

    def _pages(
        self,
        method: str,
        path: str,
        query: dict[str, Any],
        key: str,
        stop_at: int | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        params = dict(query)
        for _ in range(_MAX_PAGES):
            payload = self._json(method, path, query=params)
            batch = payload.get(key) or []
            if not isinstance(batch, list):
                raise KalshiRequestError(f"{path} response field {key} is not a list")
            rows.extend(item for item in batch if isinstance(item, dict))
            if stop_at is not None and len(rows) >= stop_at:
                return rows[:stop_at]
            cursor = payload.get("cursor") or ""
            if not cursor:
                return rows
            params["cursor"] = cursor
        raise KalshiRequestError(f"pagination exceeded {_MAX_PAGES} pages for {path}")

    def _json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = None if body is None else json.dumps(body, separators=(",", ":")).encode()
        last_status: int | None = None
        last_body = b""
        for attempt in range(self.max_retries + 1):
            try:
                response = self._send(method, path, query=query, body=payload)
            except OSError as exc:
                if method != "GET" or attempt == self.max_retries:
                    raise KalshiRequestError(f"{method} {path} failed: {exc}") from exc
                self._sleeper(min(_RETRY_CAP_S, 0.25 * (2**attempt)))
                continue
            if response.status in (200, 201):
                return _decode(response.body, path)
            if response.status == 401:
                raise KalshiAuthError(_error_text(response.status, response.body))
            retryable = response.status == 429 or (response.status == 503 and method == "GET") or (
                response.status >= 500 and method == "GET"
            )
            if retryable:
                last_status = response.status
                last_body = response.body
                if attempt == self.max_retries:
                    break
                self._sleeper(_retry_after(response.headers, attempt))
                continue
            raise KalshiRequestError(_error_text(response.status, response.body), status=response.status)
        text = _error_text(last_status or 0, last_body)
        if last_status == 429:
            raise KalshiRateLimitError(text)
        raise KalshiRequestError(text, status=last_status)

    def _send(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None,
        body: bytes | None,
    ) -> HttpResponse:
        signed_path = API_PREFIX + path
        url = self.base_url + signed_path
        if query:
            clean = {k: v for k, v in query.items() if v is not None}
            url = url + "?" + urllib.parse.urlencode(clean)
        headers = {
            "Accept": "application/json",
            "User-Agent": "volcast-kalshi-client/0.1",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.credentials is None:
            raise KalshiAuthError("live trading requires KalshiCredentials")
        headers.update(
            sign_request(
                self.credentials.key_id,
                self.credentials.private_key_pem,
                method,
                signed_path,
                timestamp_ms=str(self._clock_ms()),
            )
        )
        return self._transport.send(method, url, headers, body, self.timeout)


def _wire(request: OrderRequest) -> dict[str, Any]:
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
    }
    if request.expiration_time is not None:
        body["expiration_time"] = request.expiration_time
    return body


def _order_from_create(request: OrderRequest, payload: Mapping[str, Any], *, dry_run: bool) -> Order:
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
    return Order(
        order_id=str(payload["order_id"]),
        client_order_id=_optional_str(payload.get("client_order_id")) or request.client_order_id,
        ticker=request.ticker,
        book_side=request.side,
        outcome_side=_OUTCOME_FROM_BOOK[request.side],
        status=status,
        yes_price=price,
        initial_count=float(request.count),
        fill_count=fill,
        remaining_count=remaining,
        dry_run=dry_run,
    )


def _order_from_rest(row: Mapping[str, Any], *, dry_run: bool) -> Order:
    book, outcome = _direction(row)
    return Order(
        order_id=_required_str(row, "order_id"),
        client_order_id=_optional_str(row.get("client_order_id")),
        ticker=_required_str(row, "ticker"),
        book_side=book,
        outcome_side=outcome,
        status=_required_str(row, "status"),
        yes_price=_fp(row.get("yes_price_dollars"), "yes_price_dollars"),
        initial_count=_fp(row.get("initial_count_fp"), "initial_count_fp"),
        fill_count=_fp(row.get("fill_count_fp"), "fill_count_fp"),
        remaining_count=_fp(row.get("remaining_count_fp"), "remaining_count_fp"),
        dry_run=dry_run,
    )


def _position(row: Mapping[str, Any]) -> Position:
    return Position(
        ticker=_required_str(row, "ticker"),
        contracts=_fp(row.get("position_fp"), "position_fp"),
        market_exposure=_fp(row.get("market_exposure_dollars"), "market_exposure_dollars"),
        realized_pnl=_fp(row.get("realized_pnl_dollars"), "realized_pnl_dollars"),
        fees_paid=_fp(row.get("fees_paid_dollars"), "fees_paid_dollars"),
    )


def _fill(row: Mapping[str, Any]) -> Fill:
    book, outcome = _direction(row)
    fill_id = row.get("fill_id") or row.get("trade_id")
    if not isinstance(fill_id, str) or not fill_id:
        raise KalshiRequestError("fill response has no fill_id")
    ticker = row.get("ticker") or row.get("market_ticker")
    if not isinstance(ticker, str) or not ticker:
        raise KalshiRequestError("fill response has no ticker")
    return Fill(
        fill_id=fill_id,
        order_id=_required_str(row, "order_id"),
        ticker=ticker,
        book_side=book,
        outcome_side=outcome,
        count=_fp(row.get("count_fp"), "count_fp"),
        yes_price=_fp(row.get("yes_price_dollars"), "yes_price_dollars"),
        fee=_fp(row.get("fee_cost"), "fee_cost"),
        is_taker=_required_bool(row, "is_taker"),
    )


def _direction(row: Mapping[str, Any]) -> tuple[str, str]:
    book = row.get("book_side")
    outcome = row.get("outcome_side")
    if book in _OUTCOME_FROM_BOOK and outcome in _BOOK_FROM_OUTCOME:
        if _OUTCOME_FROM_BOOK[str(book)] != outcome:
            raise KalshiRequestError("book_side and outcome_side disagree")
        return str(book), str(outcome)
    if book in _OUTCOME_FROM_BOOK:
        return str(book), _OUTCOME_FROM_BOOK[str(book)]
    if outcome in _BOOK_FROM_OUTCOME:
        return _BOOK_FROM_OUTCOME[str(outcome)], str(outcome)
    raise KalshiRequestError("response has neither book_side nor outcome_side")


def _decode(body: bytes, path: str) -> dict[str, Any]:
    if not body:
        raise KalshiRequestError(f"empty response from {path}")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise KalshiRequestError(f"non-JSON response from {path}") from exc
    if not isinstance(payload, dict):
        raise KalshiRequestError(f"response from {path} is not an object")
    return payload


def _error_text(status: int, body: bytes) -> str:
    text = body.decode("utf-8", errors="replace")[:300]
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeError):
        payload = None
    if isinstance(payload, dict):
        code = payload.get("code") or ""
        message = payload.get("message") or payload.get("error") or ""
        return f"HTTP {status} {code} {message}".strip()
    return f"HTTP {status} {text}".strip()


def _retry_after(headers: Mapping[str, str], attempt: int) -> float:
    raw = None
    for key, value in headers.items():
        if key.lower() == "retry-after":
            raw = value
            break
    if raw is not None:
        try:
            return min(_RETRY_CAP_S, max(0.0, float(raw)))
        except ValueError:
            try:
                when = parsedate_to_datetime(raw)
            except (TypeError, ValueError, OverflowError):
                when = None
            if when is not None:
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                delay = (when - datetime.now(timezone.utc)).total_seconds()
                return min(_RETRY_CAP_S, max(0.0, delay))
    return min(_RETRY_CAP_S, 0.25 * (2**attempt))


def _header_map(headers: Mapping[str, str]) -> dict[str, str]:
    return {str(k): str(v) for k, v in headers.items()}


def _on_grid(value: float, places: int) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(number):
        return False
    scale = 10**places
    return abs(number * scale - round(number * scale)) < 1e-6


def _fp(value: Any, field: str) -> float:
    if isinstance(value, bool) or value is None or value == "":
        raise KalshiRequestError(f"response missing {field}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise KalshiRequestError(f"bad {field}: {value!r}") from exc
    if not math.isfinite(number):
        raise KalshiRequestError(f"non-finite {field}")
    return number


def _cents(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KalshiRequestError(
            f"{field} is not an integer cent amount; refusing to guess a dollar string"
        )
    return float(value) / 100.0


def _required_bool(row: Mapping[str, Any], field: str) -> bool:
    value = row.get(field)
    if not isinstance(value, bool):
        raise KalshiRequestError(f"response missing {field}")
    return value


def _required_str(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise KalshiRequestError(f"response missing {field}")
    return value


def _optional_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "DEMO_BASE",
    "PROD_BASE",
    "Balance",
    "CancelResult",
    "Fill",
    "KalshiAuthError",
    "KalshiClient",
    "KalshiCredentials",
    "KalshiError",
    "KalshiRateLimitError",
    "KalshiRequestError",
    "Order",
    "OrderRequest",
    "Position",
]
