"""Authenticated Kalshi WebSocket markout collector.

This collector is read-only. It requires a Kalshi API key ID and PEM private-key
path because Kalshi requires authentication for public WebSocket sessions.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path

from .kalshi_live import WS_URL, auth_headers
from .kalshi_markout import HORIZONS, _db, _get_json, _number, report

LIMIT = 50


def liquid_tickers(limit: int) -> list[str]:
    payload = _get_json("/markets", {"status": "open", "limit": 1000, "mve_filter": "exclude"})
    markets = [
        market for market in payload.get("markets", [])
        if float(market.get("volume_24h_fp") or market.get("volume_fp") or 0) > 0
    ]
    markets.sort(key=lambda market: float(market.get("volume_24h_fp") or market.get("volume_fp") or 0), reverse=True)
    return [str(market["ticker"]) for market in markets[:limit]]


def mid_from_ticker(message: dict) -> float | None:
    bid = _number(message.get("yes_bid_dollars"))
    ask = _number(message.get("yes_ask_dollars"))
    if bid is None or ask is None or bid < 0 or ask < bid:
        return None
    return (bid + ask) / 2


def trade_from_message(message: dict) -> tuple[str, str, float, float] | None:
    ticker = message.get("market_ticker") or message.get("ticker")
    side = message.get("taker_outcome_side") or message.get("taker_side")
    if not ticker or side not in {"yes", "no"}:
        return None
    price = _number(message.get(f"{side}_price_dollars"))
    contracts = _number(message.get("count_fp", message.get("count")))
    if price is None or contracts is None or contracts <= 0:
        return None
    return str(ticker), str(side), price, contracts


def _subscribe(socket, tickers: list[str]) -> None:
    socket.send(json.dumps({
        "id": 1,
        "cmd": "subscribe",
        "params": {"channels": ["ticker", "trade"], "market_tickers": tickers},
    }))


def _resolve_due(db: sqlite3.Connection, events: OrderedDict[str, dict], mids: dict[str, float], now: float) -> int:
    resolved = 0
    for trade_id, event in list(events.items()):
        markouts = event["markouts"]
        due = [horizon for horizon in HORIZONS if str(horizon) not in markouts and now - event["received_at"] >= horizon]
        current = mids.get(event["ticker"])
        if current is None or not due:
            continue
        sign = 1 if event["side"] == "yes" else -1
        for horizon in due:
            markouts[str(horizon)] = round(sign * (current - event["pre_mid"]), 6)
            resolved += 1
        db.execute("UPDATE markout_events SET markouts=? WHERE trade_id=?", (json.dumps(markouts), trade_id))
        if len(markouts) == len(HORIZONS):
            events.pop(trade_id, None)
    if resolved:
        db.commit()
    return resolved


def collect(db_path: Path, duration: int, key_id: str, private_key_path: Path, market_limit: int) -> int:
    from websockets.sync.client import connect

    tickers = liquid_tickers(market_limit)
    if not tickers:
        raise RuntimeError("No liquid open Kalshi markets were found")

    db = _db(db_path)
    seen = {row[0] for row in db.execute("SELECT trade_id FROM markout_events")}
    pending: OrderedDict[str, dict] = OrderedDict()
    mids: dict[str, float] = {}
    events = 0
    deadline = time.monotonic() + duration
    headers = auth_headers(key_id, private_key_path.read_bytes())
    print(f"Connecting to Kalshi WebSocket for {len(tickers)} liquid markets")
    print(f"Collecting synchronized markouts for {duration}s. Read-only.")

    with connect(
        WS_URL,
        additional_headers=headers,
        open_timeout=15,
        close_timeout=5,
        max_size=4 * 1024 * 1024,
    ) as socket:
        _subscribe(socket, tickers)
        # recv(timeout=1) below provides the polling timeout for the synchronous client.
        while time.monotonic() < deadline:
            now = time.time()
            try:
                raw = socket.recv(timeout=1)
            except TimeoutError:
                _resolve_due(db, pending, mids, now)
                continue
            if raw is None:
                break
            payload = json.loads(raw)
            message_type = payload.get("type")
            message = payload.get("msg") or {}
            if message_type == "ticker":
                ticker = message.get("market_ticker")
                mid = mid_from_ticker(message)
                if ticker and mid is not None:
                    mids[str(ticker)] = mid
            elif message_type == "trade":
                parsed = trade_from_message(message)
                if parsed is None:
                    continue
                ticker, side, price, contracts = parsed
                pre_mid = mids.get(ticker)
                trade_id = str(message.get("trade_id", ""))
                if not trade_id or trade_id in seen or pre_mid is None:
                    continue
                received_at = time.time()
                db.execute(
                    """INSERT OR IGNORE INTO markout_events
                       (trade_id, ticker, observed_at, side, price, contracts, pre_mid, is_block_trade)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (trade_id, ticker, received_at, side, price, contracts, pre_mid, int(bool(message.get("is_block_trade")))),
                )
                db.commit()
                seen.add(trade_id)
                pending[trade_id] = {"ticker": ticker, "side": side, "pre_mid": pre_mid, "received_at": received_at, "markouts": {}}
                events += 1
            _resolve_due(db, pending, mids, time.time())
            print(f"  events={events} pending={len(pending)} markets={len(mids)}", end="\r")
    print()
    # A later `markout-ws-report` resolves any horizons that mature after capture.
    db.close()
    return events


def run(args: argparse.Namespace) -> int:
    key_id = args.api_key or os.getenv("VOLCAST_KALSHI_API_KEY")
    private_key = args.private_key or os.getenv("VOLCAST_KALSHI_PRIVATE_KEY_PATH")
    if not key_id or not private_key:
        raise SystemExit("Set VOLCAST_KALSHI_API_KEY and VOLCAST_KALSHI_PRIVATE_KEY_PATH, or pass --api-key and --private-key.")
    collect(Path(args.db), args.duration, key_id, Path(private_key), args.markets)
    report(Path(args.db))
    return 0
