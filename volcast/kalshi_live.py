"""Anonymous Kalshi executions via WebSocket, with a public REST fallback."""

from __future__ import annotations

import base64
import json
import time
from collections import OrderedDict
from threading import Lock, Thread
from urllib.request import urlopen

from .kalshi_tracker import API_BASE

WS_PATH = "/trade-api/ws/v2"
WS_URL = f"wss://external-api-ws.kalshi.com{WS_PATH}"
LIMIT = 200


def parse_trade(row: dict) -> dict | None:
    side = row.get("taker_outcome_side") or row.get("taker_side")
    ticker = row.get("market_ticker") or row.get("ticker")
    trade_id = row.get("trade_id")
    timestamp = row.get("ts_ms") or row.get("ts") or row.get("created_time")
    if side not in {"yes", "no"} or not ticker or not trade_id or not timestamp:
        return None
    try:
        price = float(row[f"{side}_price_dollars"])
        count = float(row.get("count_fp", row.get("count")))
    except (KeyError, TypeError, ValueError):
        return None
    if not 0 <= price <= 1 or not 0 < count < float("inf"):
        return None
    return {"id": trade_id, "ticker": ticker, "side": side, "price": price,
            "contracts": count, "dollars": round(count * price, 2), "timestamp": timestamp}


def auth_headers(key_id: str, pem: bytes) -> dict[str, str]:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519, padding

    timestamp = str(time.time_ns() // 1_000_000)
    message = f"{timestamp}GET{WS_PATH}".encode()
    key = serialization.load_pem_private_key(pem, password=None)
    if isinstance(key, ed25519.Ed25519PrivateKey):
        signature = key.sign(message)
    else:
        digest = hashes.SHA256()
        signature = key.sign(
            message,
            padding.PSS(mgf=padding.MGF1(digest), salt_length=digest.digest_size),
            digest,
        )
    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        "KALSHI-ACCESS-TIMESTAMP": timestamp,
    }


class KalshiLiveFeed:
    def __init__(self) -> None:
        self._lock = Lock()
        self._thread: Thread | None = None
        self._stream: OrderedDict[str, dict] = OrderedDict()
        self._connected = False
        self._polled: list[dict] = []
        self._next_poll = 0.0
        self._polling = False
        self._poll_error = False

    def snapshot(self, key_id: str | None = None, pem_path=None) -> dict:
        with self._lock:
            if key_id and pem_path and self._thread is None:
                self._thread = Thread(target=self._listen, args=(key_id, pem_path), daemon=True)
                self._thread.start()
            poll = (not self._connected or not self._stream) and not self._polling and time.monotonic() >= self._next_poll
            if poll:
                self._polling = True
        if poll:
            try:
                with urlopen(f"{API_BASE}/markets/trades?limit={LIMIT}", timeout=6) as response:
                    payload = json.load(response)
                trades = {trade["id"]: trade for row in payload["trades"] if (trade := parse_trade(row))}
                with self._lock:
                    self._polled = list(trades.values())
                    self._poll_error = False
            except (OSError, ValueError, KeyError, TypeError):
                with self._lock:
                    self._poll_error = True
            finally:
                with self._lock:
                    self._polling = False
                    self._next_poll = time.monotonic() + (20 if self._poll_error else 5)
        with self._lock:
            if self._connected and self._stream:
                return {"status": "live", "trades": list(reversed(self._stream.values()))}
            return {"status": "cached" if self._poll_error else "polling", "trades": self._polled}

    def _listen(self, key_id, pem_path) -> None:
        from websockets.sync.client import connect

        backoff = 2
        while True:
            try:
                headers = auth_headers(key_id, pem_path.read_bytes())
                with connect(WS_URL, additional_headers=headers, open_timeout=10) as socket:
                    socket.send(json.dumps({"id": 1, "cmd": "subscribe", "params": {"channels": ["trade"]}}))
                    for raw in socket:
                        message = json.loads(raw)
                        if message.get("type") == "error":
                            break
                        if message.get("type") == "subscribed":
                            with self._lock:
                                self._connected = True
                                self._stream.clear()
                        if message.get("type") == "trade" and (trade := parse_trade(message["msg"])):
                            with self._lock:
                                self._stream[trade["id"]] = trade
                                if len(self._stream) > LIMIT:
                                    self._stream.popitem(last=False)
                            backoff = 2
            except Exception:
                # The public REST fallback stays available during reconnects.
                pass
            finally:
                with self._lock:
                    self._connected = False
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)


live_feed = KalshiLiveFeed()
