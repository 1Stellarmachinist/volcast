"""Perp client. The transport is in-memory. Nothing here opens a socket."""

from __future__ import annotations

import json

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from volcast.kalshi_client import (
    HttpResponse,
    KalshiAuthError,
    KalshiClient,
    KalshiCredentials,
    KalshiRequestError,
    OrderRequest,
)
from volcast.kalshi_perp import (
    KalshiPerpClient,
    KalshiPerpData,
    PerpOrderRequest,
)


@pytest.fixture(scope="module")
def pem() -> bytes:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


class FakeTransport:
    def __init__(self, responses: list[tuple[int, dict, dict]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def send(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": dict(headers), "body": body})
        if not self._responses:
            raise AssertionError(f"unexpected {method} {url}")
        status, hdrs, payload = self._responses.pop(0)
        return HttpResponse(status, hdrs, json.dumps(payload).encode())


def _request(**overrides) -> PerpOrderRequest:
    base = dict(ticker="KXBTCPERP", side="bid", count=1, price=4.6769)
    base.update(overrides)
    return PerpOrderRequest(**base)


def test_event_order_still_rejects_a_perp_price():
    with pytest.raises(ValueError, match="between 0 and 1"):
        OrderRequest(ticker="KXBTCPERP", side="bid", count=1, price=4.6769)


def test_perp_order_accepts_a_contract_price_and_a_sub_dollar_alt():
    btc = _request()
    assert btc.price == pytest.approx(4.6769)
    ada = _request(ticker="KXADAPERP", price=0.1280)
    assert ada.price == pytest.approx(0.128)
    with pytest.raises(ValueError):
        _request(price=0)
    with pytest.raises(ValueError):
        _request(price=-1)
    with pytest.raises(ValueError, match="reduce_only"):
        _request(reduce_only=True, time_in_force="good_till_canceled")
    fok = _request(reduce_only=True, time_in_force="fill_or_kill")
    assert fok.reduce_only is True


def test_dry_run_is_the_default_and_live_needs_both_flags(pem):
    transport = FakeTransport([])
    paper = KalshiPerpClient(KalshiCredentials("key", pem), transport=transport)
    assert paper.dry_run is True
    assert paper.allow_live is False
    order = paper.place_order(_request())
    assert order.dry_run is True
    assert order.price == pytest.approx(4.6769)
    assert order.ticker == "KXBTCPERP"
    assert transport.calls == []
    assert paper.positions() == []
    assert paper.balance().dry_run is True
    assert paper.risk().dry_run is True
    with pytest.raises(KalshiRequestError, match="margin/fills"):
        paper.fills()

    with pytest.raises(KalshiAuthError, match="allow_live"):
        KalshiPerpClient(KalshiCredentials("key", pem), dry_run=False, transport=transport)
    with pytest.raises(TypeError):
        KalshiPerpClient(dry_run=False, allow_live="true")  # type: ignore[arg-type]


def test_live_place_posts_the_margin_route_and_a_dollar_price(pem):
    transport = FakeTransport(
        [
            (
                201,
                {},
                {
                    "order_id": "ord-1",
                    "client_order_id": "cid-1",
                    "fill_count": "0.00",
                    "remaining_count": "1.00",
                },
            )
        ]
    )
    client = KalshiPerpClient(
        KalshiCredentials("key", pem),
        dry_run=False,
        allow_live=True,
        transport=transport,
        sleeper=lambda _s: None,
        clock_ms=lambda: 1_700_000_000_000,
    )
    order = client.place_order(_request(client_order_id="cid-1"))
    assert order.order_id == "ord-1"
    assert order.dry_run is False
    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"].endswith("/trade-api/v2/margin/orders")
    body = json.loads(call["body"])
    assert body["price"] == "4.6769"
    assert body["side"] == "bid"
    assert body["ticker"] == "KXBTCPERP"
    assert "KALSHI-ACCESS-SIGNATURE" in call["headers"]
    with pytest.raises(TypeError):
        client.place_order(OrderRequest(ticker="X", side="bid", count=1, price=0.5))  # type: ignore[arg-type]


def test_event_client_is_not_the_perp_client():
    assert not issubclass(KalshiClient, KalshiPerpClient)


def test_public_data_parses_marks_funding_and_refuses_a_15_minute_candle(pem):
    market = {
        "ticker": "KXBTCPERP",
        "title": "0.0001 BTC",
        "status": "active",
        "asset_class": "Crypto",
        "contract_size": "0.000100",
        "underlying_multiplier": "1.000000",
        "tick_size": "0.0001",
        "price": "4.6769",
        "bid": "4.6760",
        "ask": "4.6770",
        "volume_24h_notional_value_dollars": "329961747.03",
        "open_interest_notional_value_dollars": "27427544.42",
        "leverage_estimate": 4.7969,
        "funding_cap": 0.02,
        "funding_deadband": 0.0001,
        "fractional_trading_enabled": False,
        "reference_price": {"price": "4.6750", "ts_ms": 10},
        "settlement_mark_price": {"price": "4.6789", "ts_ms": 11},
        "liquidation_mark_price": {"price": "4.6769", "ts_ms": 12},
    }
    candle = {
        "end_period_ts": 1_700_000_000,
        "price": {"open": "4.70", "high": "4.80", "low": "4.60", "close": "4.75"},
        "volume": "10.00",
        "volume_notional_value_dollars": "47.50",
        "open_interest": "100.00",
    }
    transport = FakeTransport(
        [
            (200, {}, {"markets": [market]}),
            (200, {}, {"market": market}),
            (200, {}, {"candlesticks": [candle], "ticker": "KXBTCPERP"}),
            (
                200,
                {},
                {
                    "funding_rates": [
                        {
                            "market_ticker": "KXBTCPERP",
                            "funding_time": "2026-12-07T21:00:00Z",
                            "funding_rate": 0.000179,
                            "mark_price": "4.7661",
                        },
                        {
                            "market_ticker": "KXBTCPERP",
                            "funding_time": "2026-12-07T13:00:00Z",
                            "funding_rate": 0,
                            "mark_price": "4.7000",
                        },
                    ]
                },
            ),
            (
                200,
                {},
                {
                    "market_ticker": "KXBTCPERP",
                    "funding_rate": 0.0001,
                    "mark_price": "4.6800",
                    "next_funding_time": "2026-12-08T05:00:00Z",
                    "premium_index": "0.0002",
                },
            ),
        ]
    )
    data = KalshiPerpData(transport=transport, sleeper=lambda _s: None)
    markets = data.list_markets()
    assert markets[0].ticker == "KXBTCPERP"
    assert markets[0].last_price == pytest.approx(4.6769)
    assert markets[0].reference_price.price == pytest.approx(4.675)
    assert markets[0].settlement_mark_price.ts_ms == 11
    assert markets[0].leverage_estimate == pytest.approx(4.7969)
    assert markets[0].funding_cap == pytest.approx(0.02)
    assert data.get_market("KXBTCPERP").contract_size == pytest.approx(0.0001)
    candles = data.candlesticks("KXBTCPERP", start_ts=1, end_ts=2, period_interval=60)
    assert candles[0].close == pytest.approx(4.75)
    with pytest.raises(ValueError, match="15-minute"):
        data.candlesticks("KXBTCPERP", start_ts=1, end_ts=2, period_interval=15)
    prints = data.funding_history("KXBTCPERP")
    assert [row.funding_time for row in prints] == ["2026-12-07T13:00:00Z", "2026-12-07T21:00:00Z"]
    assert prints[0].funding_rate == 0.0
    estimate = data.funding_estimate("KXBTCPERP")
    assert estimate.mark_price == pytest.approx(4.68)
    assert estimate.next_funding_time.startswith("2026-12-08")
    assert all(call["method"] == "GET" for call in transport.calls)
    assert all("KALSHI-ACCESS-KEY" not in call["headers"] for call in transport.calls)
    assert "/margin/markets" in transport.calls[0]["url"]


def test_positions_parse_roe_percent_and_a_null_margin(pem):
    transport = FakeTransport(
        [
            (
                200,
                {},
                {
                    "positions": [
                        {
                            "subaccount": 64,
                            "subaccount_type": "isolated",
                            "market_ticker": "KXBTCPERP",
                            "position": "10.00",
                            "entry_price": "4.5000",
                            "unrealized_pnl": "1.500000",
                            "fees": "0.120000",
                            "margin_used": "4.000000",
                            "roe": 37.5,
                            "is_portfolio": False,
                        },
                        {
                            "subaccount": 0,
                            "subaccount_type": "cross",
                            "market_ticker": "KXETHPERP",
                            "position": "-2.00",
                            "entry_price": "1.4000",
                            "unrealized_pnl": "0.100000",
                            "fees": "0.010000",
                            "margin_used": None,
                            "roe": None,
                            "is_portfolio": True,
                        },
                    ]
                },
            ),
            (
                200,
                {},
                {
                    "account_leverage": 1.2,
                    "total_position_notional": "50.000000",
                    "total_maintenance_margin": "40.000000",
                    "positions": [
                        {
                            "subaccount": 64,
                            "subaccount_type": "isolated",
                            "market_ticker": "KXBTCPERP",
                            "position": "10.00",
                            "mark_price": "4.6500",
                            "position_notional": "46.500000",
                            "is_portfolio": False,
                            "position_leverage": 2.1,
                            "maintenance_margin_required": "22.000000",
                            "estimated_liquidation_price": "3.9000",
                        }
                    ],
                },
            ),
        ]
    )
    client = KalshiPerpClient(
        KalshiCredentials("key", pem),
        dry_run=False,
        allow_live=True,
        transport=transport,
        sleeper=lambda _s: None,
        clock_ms=lambda: 1_700_000_000_000,
    )
    positions = client.positions()
    assert positions[0].contracts == pytest.approx(10)
    assert positions[0].roe_percent == pytest.approx(37.5)
    assert positions[0].roe_fraction == pytest.approx(0.375)
    assert positions[0].margin_used == pytest.approx(4)
    assert positions[1].is_portfolio is True
    assert positions[1].roe_fraction is None
    assert positions[1].margin_used is None
    risk = client.risk()
    assert risk.positions[0].position_leverage == pytest.approx(2.1)
    assert risk.positions[0].mark_price == pytest.approx(4.65)
    assert risk.account_leverage == pytest.approx(1.2)
    assert transport.calls[0]["url"].endswith("/trade-api/v2/margin/positions")
    assert "/margin/risk" in transport.calls[1]["url"]
