"""Live, read-only Kalshi aggressor markout study."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from .kalshi_tracker import API_BASE

HORIZONS = (15, 30, 60, 300, 900)


def _get_json(path: str, params: dict[str, object] | None = None) -> dict:
    query = urllib.parse.urlencode(params or {})
    url = f"{API_BASE}{path}?{query}" if query else f"{API_BASE}{path}"
    request = urllib.request.Request(url, headers={"User-Agent": "volcast-markout/1.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def _number(value: object) -> float | None:
    try:
        result = float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    if result is None or result != result or result == float("inf") or result == float("-inf"):
        return None
    return result


def _timestamp(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value) / 1000 if value > 1e12 else float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _mid(market: dict) -> float | None:
    bid = _number(market.get("yes_bid_dollars"))
    ask = _number(market.get("yes_ask_dollars"))
    if bid is None or ask is None or bid < 0 or ask < bid:
        return None
    return (bid + ask) / 2


def _market(ticker: str) -> tuple[str, float | None]:
    try:
        payload = _get_json(f"/markets/{urllib.parse.quote(ticker, safe='')}")
        return ticker, _mid(payload.get("market", {}))
    except (OSError, ValueError, KeyError, TypeError):
        return ticker, None


def _trades() -> list[dict]:
    try:
        return _get_json("/markets/trades", {"limit": 1000}).get("trades", [])
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute(
        """CREATE TABLE IF NOT EXISTS markout_events (
            trade_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, observed_at REAL NOT NULL,
            side TEXT NOT NULL, price REAL NOT NULL, contracts REAL NOT NULL,
            pre_mid REAL NOT NULL, is_block_trade INTEGER NOT NULL DEFAULT 0,
            markouts TEXT NOT NULL DEFAULT '{}'
        )"""
    )
    db.commit()
    return db


def _quote_many(tickers: set[str], workers: int = 8) -> dict[str, float]:
    quotes: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(tickers)))) as pool:
        futures = [pool.submit(_market, ticker) for ticker in tickers]
        for future in as_completed(futures):
            ticker, mid = future.result()
            if mid is not None:
                quotes[ticker] = mid
    return quotes


def collect(db_path: Path, duration: int, interval: float, max_tickers: int) -> int:
    db = _db(db_path)
    seen = {row[0] for row in db.execute("SELECT trade_id FROM markout_events")}
    deadline = time.time() + duration
    loops = 0
    events = 0
    print(f"Collecting markout events for {duration}s. Read-only public Kalshi data.")
    while time.time() < deadline:
        before_trades = _trades()
        candidate_tickers = {str(row.get("ticker", "")) for row in before_trades if row.get("ticker")}
        candidate_tickers = set(list(candidate_tickers)[:max_tickers])
        pre_quotes = _quote_many(candidate_tickers)
        now = time.time()
        for row in before_trades:
            trade_id = str(row.get("trade_id", ""))
            ticker = str(row.get("ticker", ""))
            side = str(row.get("taker_outcome_side") or row.get("taker_side") or "")
            price = _number(row.get("yes_price_dollars") if side == "yes" else row.get("no_price_dollars"))
            contracts = _number(row.get("count_fp"))
            observed = _timestamp(row.get("created_time")) or now
            pre_mid = pre_quotes.get(ticker)
            if not trade_id or trade_id in seen or side not in {"yes", "no"} or price is None or contracts is None or pre_mid is None:
                continue
            db.execute(
                """INSERT OR IGNORE INTO markout_events
                   (trade_id, ticker, observed_at, side, price, contracts, pre_mid, is_block_trade)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (trade_id, ticker, observed, side, price, contracts, pre_mid, int(bool(row.get("is_block_trade")))),
            )
            seen.add(trade_id)
            events += 1
        db.commit()
        resolve(db_path)
        loops += 1
        print(f"  sample {loops}: events={events} markets={len(candidate_tickers)} remaining={max(0, deadline - time.time()):.0f}s", end="\r")
        time.sleep(max(0.1, interval))
    print()
    db.close()
    return events


def resolve(db_path: Path) -> int:
    db = _db(db_path)
    pending = list(db.execute("SELECT trade_id, ticker, observed_at, side, pre_mid, markouts FROM markout_events"))
    now = time.time()
    due_rows: list[tuple] = []
    tickers: set[str] = set()
    for row in pending:
        trade_id, ticker, observed_at, side, pre_mid, raw_markouts = row
        markouts = json.loads(raw_markouts or "{}")
        due = [h for h in HORIZONS if str(h) not in markouts and now >= observed_at + h]
        if due:
            due_rows.append((trade_id, ticker, side, pre_mid, markouts, due))
            tickers.add(ticker)
    quotes = _quote_many(tickers)
    resolved = 0
    for trade_id, ticker, side, pre_mid, markouts, due in due_rows:
        current = quotes.get(ticker)
        if current is None:
            continue
        sign = 1 if side == "yes" else -1
        for horizon in due:
            markouts[str(horizon)] = round(sign * (current - pre_mid), 6)
            resolved += 1
        db.execute("UPDATE markout_events SET markouts=? WHERE trade_id=?", (json.dumps(markouts), trade_id))
    db.commit()
    db.close()
    return resolved



def report(db_path: Path) -> None:
    db = _db(db_path)
    rows = list(db.execute("SELECT side, price, contracts, pre_mid, markouts FROM markout_events"))
    print("\nKalshi aggressor markout report")
    print(f"Events recorded: {len(rows)}")
    print("Positive markout means following the taker moved in the taker direction.")
    print("Fade P&L before execution costs is the negative of follow markout.")
    print("\n  horizon | resolved | follow mean cents | follow median cents | follow win% | fade mean cents")
    print("  --------|----------|-------------|----------------|-------------|-----------")
    for horizon in HORIZONS:
        values = [json.loads(raw or "{}").get(str(horizon)) for _, _, _, _, raw in rows]
        values = [float(value) for value in values if value is not None]
        if not values:
            print(f"  {horizon:>7}s |        0 | unavailable")
            continue
        cents = [value * 100 for value in values]
        print(f"  {horizon:>7}s | {len(values):>8} | {mean(cents):>11.3f} | {median(cents):>14.3f} | {sum(v > 0 for v in cents) / len(cents) * 100:>10.1f}% | {-mean(cents):>9.3f}")
    print("\nCost reference")
    print("  Near a 50-cent contract, a 20-contract taker round trip can cost roughly 4.5 cents including a 1-cent spread and two fees.")
    print("  Markout is a signal diagnostic. It is not executable P&L.")
    db.close()


def run(args: argparse.Namespace) -> int:
    if args.action == "markout":
        collect(args.db, args.duration, args.interval, args.max_tickers)
        # Resolve only horizons that have matured, then print the current report.
        resolve(args.db)
        report(args.db)
        return 0
    if args.action == "markout-report":
        resolve(args.db)
        report(args.db)
        return 0
    raise ValueError(f"unsupported Kalshi action {args.action}")
