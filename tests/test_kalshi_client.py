"""Kalshi trading client. The transport is in-memory. Nothing here opens a socket."""

from __future__ import annotations

import base64
import json
import urllib.error
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from volcast.kalshi_client import (
    DEMO_BASE,
    PROD_BASE,
    Balance,
    KalshiAuthError,
    KalshiClient,
    KalshiCredentials,
    KalshiRateLimitError,
    KalshiRequestError,
    OrderRequest,
)
from volcast.kalshi_live import WS_PATH, auth_headers

API = "/trade-api/v2"


@pytest.fixture(scope="module")
def rsa_key():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return key, pem


def _creds(pem: bytes) -> KalshiCredentials:
    return KalshiCredentials("key-1", pem)


def _verify_rsa(key, headers: dict[str, str], method: str, path: str) -> None:
    signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    message = f"{headers['KALSHI-ACCESS-TIMESTAMP']}{method}{path}".encode()
    key.public_key().verify(
        signature,
        message,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256().digest_size),
        hashes.SHA256(),
    )


class FakeTransport:
    def __init__(self, responses: list[tuple[int, dict, dict | list]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def send(self, method, url, headers, body, timeout):
        from volcast.kalshi_client import HttpResponse

        self.calls.append({"method": method, "url": url, "headers": dict(headers), "body": body, "timeout": timeout})
        if not self._responses:
            raise AssertionError(f"unexpected {method} {url}")
        status, hdrs, payload = self._responses.pop(0)
        raw = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
        return HttpResponse(status, hdrs, raw)


def _client(pem: bytes, transport: FakeTransport, **kwargs) -> KalshiClient:
    return KalshiClient(
        _creds(pem),
        dry_run=False,
        transport=transport,
        sleeper=kwargs.pop("sleeper", lambda _s: None),
        clock_ms=lambda: 1_700_000_000_000,
        max_retries=kwargs.pop("max_retries", 3),
        **kwargs,
    )


def _resting(order_id: str = "ord-1") -> dict:
    return {
        "order_id": order_id,
        "client_order_id": "cid-1",
        "ticker": "HIGHNY-24JAN01-T60",
        "book_side": "bid",
        "outcome_side": "yes",
        "status": "resting",
        "yes_price_dollars": "0.5600",
        "initial_count_fp": "10.00",
        "fill_count_fp": "0.00",
        "remaining_count_fp": "10.00",
    }


def test_dry_run_is_the_default_and_never_calls_the_transport(rsa_key):
    _key, pem = rsa_key
    transport = FakeTransport([])
    client = KalshiClient(_creds(pem), transport=transport)
    assert client.dry_run is True
    order = client.place_order(OrderRequest(ticker="HIGHNY-24JAN01-T60", side="bid", count=10, price=0.56))
    assert order.dry_run is True
    assert order.order_id == "paper-1"
    assert order.book_side == "bid"
    assert order.outcome_side == "yes"
    assert order.status == "resting"
    assert client.open_orders() == [order]
    assert client.open_orders(ticker="OTHER") == []
    cancelled = client.cancel_order(order.order_id)
    assert cancelled.reduced_by == pytest.approx(10.0)
    assert cancelled.dry_run is True
    assert client.open_orders() == []
    with pytest.raises(KalshiRequestError) as caught:
        client.cancel_order(order.order_id)
    assert caught.value.status == 404
    assert client.positions() == []
    assert client.fills() == []
    balance = client.balance()
    assert balance == Balance(available=1000.0, portfolio_value=0.0, updated_ts=None, dry_run=True)
    assert transport.calls == []


def test_live_mode_requires_credentials_and_a_real_bool():
    with pytest.raises(KalshiAuthError):
        KalshiClient(dry_run=False)
    with pytest.raises(TypeError):
        KalshiClient(dry_run="false")  # type: ignore[arg-type]


def test_place_order_signs_the_v2_path_and_sends_fixed_point_fields(rsa_key):
    key, pem = rsa_key
    transport = FakeTransport(
        [
            (
                201,
                {},
                {
                    "order_id": "ord-9",
                    "client_order_id": "cid",
                    "fill_count": "0.00",
                    "remaining_count": "10.00",
                    "ts_ms": 10,
                },
            )
        ]
    )
    client = _client(pem, transport)
    request = OrderRequest(
        ticker="HIGHNY-24JAN01-T60",
        side="bid",
        count=10,
        price=0.56,
        client_order_id="cid",
    )
    order = client.place_order(request)
    assert order.order_id == "ord-9"
    assert order.status == "resting"
    assert order.dry_run is False
    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == f"{PROD_BASE}{API}/portfolio/events/orders"
    _verify_rsa(key, call["headers"], "POST", f"{API}/portfolio/events/orders")
    body = json.loads(call["body"])
    assert body["side"] == "bid"
    assert body["count"] == "10.00"
    assert body["price"] == "0.5600"
    assert body["time_in_force"] == "good_till_canceled"
    assert body["self_trade_prevention_type"] == "taker_at_cross"
    assert body["client_order_id"] == "cid"


def test_query_string_is_not_part_of_the_signature(rsa_key):
    key, pem = rsa_key
    transport = FakeTransport([(200, {}, {"orders": [_resting()], "cursor": ""})])
    client = _client(pem, transport)
    orders = client.open_orders()
    assert len(orders) == 1
    assert orders[0].yes_price == pytest.approx(0.56)
    assert orders[0].remaining_count == pytest.approx(10.0)
    call = transport.calls[0]
    assert "status=resting" in call["url"]
    _verify_rsa(key, call["headers"], "GET", f"{API}/portfolio/orders")


def test_pagination_follows_cursor_and_stops(rsa_key):
    _key, pem = rsa_key
    transport = FakeTransport(
        [
            (200, {}, {"orders": [_resting("a")], "cursor": "next"}),
            (200, {}, {"orders": [_resting("b")], "cursor": ""}),
        ]
    )
    client = _client(pem, transport)
    orders = client.open_orders()
    assert [order.order_id for order in orders] == ["a", "b"]
    assert "cursor=next" in transport.calls[1]["url"]


def test_balance_is_cents_on_the_wire_and_dollars_on_the_object(rsa_key):
    _key, pem = rsa_key
    transport = FakeTransport([(200, {}, {"balance": 12345, "portfolio_value": 5000, "updated_ts": 9})])
    balance = _client(pem, transport).balance()
    assert balance.available == pytest.approx(123.45)
    assert balance.portfolio_value == pytest.approx(50.0)
    assert balance.updated_ts == 9
    assert balance.dry_run is False


def test_positions_and_fills_parse_the_fixed_point_fields(rsa_key):
    _key, pem = rsa_key
    transport = FakeTransport(
        [
            (
                200,
                {},
                {
                    "market_positions": [
                        {
                            "ticker": "HIGHNY-24JAN01-T60",
                            "position_fp": "-2.50",
                            "market_exposure_dollars": "1.2500",
                            "realized_pnl_dollars": "0.1000",
                            "fees_paid_dollars": "0.0200",
                        }
                    ],
                    "event_positions": [],
                    "cursor": "",
                },
            ),
            (
                200,
                {},
                {
                    "fills": [
                        {
                            "fill_id": "f1",
                            "order_id": "ord-1",
                            "ticker": "HIGHNY-24JAN01-T60",
                            "book_side": "ask",
                            "count_fp": "2.50",
                            "yes_price_dollars": "0.4400",
                            "fee_cost": "0.0200",
                            "is_taker": True,
                        }
                    ],
                    "cursor": "",
                },
            ),
        ]
    )
    client = _client(pem, transport)
    position = client.positions()[0]
    assert position.contracts == pytest.approx(-2.5)
    assert position.market_exposure == pytest.approx(1.25)
    fill = client.fills()[0]
    assert fill.book_side == "ask"
    assert fill.outcome_side == "no"
    assert fill.fee == pytest.approx(0.02)
    assert fill.is_taker is True


def test_a_dollar_string_balance_is_not_guessed(rsa_key):
    _key, pem = rsa_key
    transport = FakeTransport([(200, {}, {"balance": "123.45", "portfolio_value": 1})])
    with pytest.raises(KalshiRequestError, match="cent"):
        _client(pem, transport).balance()


def test_rate_limit_retries_then_succeeds_and_eventually_raises(rsa_key):
    _key, pem = rsa_key
    sleeps: list[float] = []
    transport = FakeTransport(
        [
            (429, {"Retry-After": "0"}, {"code": "too_many_requests", "message": "slow down"}),
            (200, {}, {"balance": 100, "portfolio_value": 0, "updated_ts": 1}),
        ]
    )
    balance = _client(pem, transport, sleeper=sleeps.append).balance()
    assert balance.available == pytest.approx(1.0)
    assert sleeps == [0.0]

    exhausted = FakeTransport(
        [
            (429, {"Retry-After": "1"}, {"code": "too_many_requests", "message": "slow down"}),
            (429, {"Retry-After": "1"}, {"code": "too_many_requests", "message": "slow down"}),
        ]
    )
    with pytest.raises(KalshiRateLimitError, match="too_many_requests"):
        _client(pem, exhausted, sleeper=sleeps.append, max_retries=1).balance()


def test_post_connection_errors_are_not_retried(rsa_key):
    _key, pem = rsa_key

    class Boom:
        def send(self, method, url, headers, body, timeout):
            raise urllib.error.URLError("down")

    client = KalshiClient(_creds(pem), dry_run=False, transport=Boom(), sleeper=lambda _s: None, max_retries=3)
    with pytest.raises(KalshiRequestError, match="down"):
        client.place_order(OrderRequest("HIGHNY-24JAN01-T60", "bid", 1, 0.5))
    # One attempt only: a lost POST response might already have been accepted.


def test_unauthorized_and_rejected_orders(rsa_key):
    _key, pem = rsa_key
    denied = FakeTransport([(401, {}, {"code": "header_timestamp_expired", "message": "stale"})])
    with pytest.raises(KalshiAuthError, match="header_timestamp_expired"):
        _client(pem, denied).balance()

    bad = FakeTransport([(400, {}, {"code": "invalid_price", "message": "off tick"})])
    with pytest.raises(KalshiRequestError, match="invalid_price") as caught:
        _client(pem, bad).place_order(OrderRequest("HIGHNY-24JAN01-T60", "ask", 1, 0.5))
    assert caught.value.status == 400
    assert len(bad.calls) == 1  # not retried


def test_invalid_orders_do_not_reach_the_transport(rsa_key):
    _key, pem = rsa_key
    transport = FakeTransport([])
    client = _client(pem, transport)
    with pytest.raises(ValueError):
        client.place_order(OrderRequest("HIGHNY-24JAN01-T60", "bid", 1, 0.0))
    with pytest.raises(ValueError):
        client.place_order(OrderRequest("HIGHNY-24JAN01-T60", "bid", 1, 1.0))
    with pytest.raises(ValueError):
        client.place_order(OrderRequest("HIGHNY-24JAN01-T60", "yes", 1, 0.5))
    with pytest.raises(ValueError, match="reduce_only"):
        client.place_order(
            OrderRequest("HIGHNY-24JAN01-T60", "bid", 1, 0.5, reduce_only=True)
        )
    with pytest.raises(ValueError, match="expiration"):
        client.place_order(
            OrderRequest(
                "HIGHNY-24JAN01-T60",
                "bid",
                1,
                0.5,
                time_in_force="immediate_or_cancel",
                expiration_time=1_800_000_000,
            )
        )
    assert transport.calls == []


def test_cancel_signs_the_v2_delete_path(rsa_key):
    key, pem = rsa_key
    transport = FakeTransport([(200, {}, {"order_id": "ord-9", "reduced_by": "4.00", "ts_ms": 11})])
    result = _client(pem, transport).cancel_order("ord-9")
    assert result.reduced_by == pytest.approx(4.0)
    assert result.dry_run is False
    call = transport.calls[0]
    assert call["method"] == "DELETE"
    assert call["url"] == f"{PROD_BASE}{API}/portfolio/events/orders/ord-9"
    _verify_rsa(key, call["headers"], "DELETE", f"{API}/portfolio/events/orders/ord-9")


def test_websocket_auth_headers_still_sign_get_on_the_ws_path():
    key = ed25519.Ed25519PrivateKey.generate()
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    headers = auth_headers("ws-key", pem)
    signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    message = f"{headers['KALSHI-ACCESS-TIMESTAMP']}GET{WS_PATH}".encode()
    key.public_key().verify(signature, message)
    assert headers["KALSHI-ACCESS-KEY"] == "ws-key"
    assert set(headers) == {"KALSHI-ACCESS-KEY", "KALSHI-ACCESS-SIGNATURE", "KALSHI-ACCESS-TIMESTAMP"}


def test_credentials_from_env_and_repr_hides_the_pem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rsa_key):
    _key, pem = rsa_key
    path = tmp_path / "kalshi.pem"
    path.write_bytes(pem)
    monkeypatch.setenv("VOLCAST_KALSHI_API_KEY", "key-1")
    monkeypatch.setenv("VOLCAST_KALSHI_PRIVATE_KEY_PATH", str(path))
    creds = KalshiCredentials.from_env()
    assert creds.key_id == "key-1"
    assert b"PRIVATE KEY" in creds.private_key_pem
    assert "PRIVATE KEY" not in repr(creds)

    monkeypatch.delenv("VOLCAST_KALSHI_API_KEY")
    with pytest.raises(KalshiAuthError, match="VOLCAST_KALSHI_API_KEY"):
        KalshiCredentials.from_env()


def test_demo_host_constant_is_the_documented_origin():
    assert DEMO_BASE == "https://external-api.demo.kalshi.co"
    assert PROD_BASE == "https://external-api.kalshi.com"
    with pytest.raises(ValueError, match="origin"):
        KalshiClient(base_url=PROD_BASE + "/trade-api/v2")
