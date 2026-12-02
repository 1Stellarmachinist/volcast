"""Local tracker for public Kalshi observations and market snapshots."""

from __future__ import annotations

import argparse
import json
import sqlite3
import urllib.parse
import urllib.request
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path.home() / ".volcast" / "kalshi_tracker.db"
API_BASE = "https://external-api.kalshi.com/trade-api/v2"


@dataclass(frozen=True)
class MarketQuote:
    ticker: str
    title: str
    yes_bid: float | None
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    volume: float
    open_interest: float
    close_time: str | None
    captured_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS leaderboard_observations (
            id INTEGER PRIMARY KEY,
            observed_at TEXT NOT NULL,
            period TEXT NOT NULL,
            category TEXT NOT NULL,
            rank INTEGER,
            trader TEXT NOT NULL,
            profit REAL,
            volume REAL,
            predictions INTEGER,
            source TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS market_snapshots (
            id INTEGER PRIMARY KEY,
            captured_at TEXT NOT NULL,
            ticker TEXT NOT NULL,
            title TEXT NOT NULL,
            yes_bid REAL,
            yes_ask REAL,
            no_bid REAL,
            no_ask REAL,
            volume REAL NOT NULL,
            open_interest REAL NOT NULL,
            close_time TEXT
        );
        CREATE TABLE IF NOT EXISTS trader_activity (
            id INTEGER PRIMARY KEY,
            trader TEXT NOT NULL,
            ticker TEXT NOT NULL,
            kind TEXT NOT NULL,
            side TEXT NOT NULL,
            price REAL,
            contracts REAL,
            observed_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS hypothetical_copies (
            id INTEGER PRIMARY KEY,
            created_at TEXT NOT NULL,
            trader TEXT NOT NULL,
            ticker TEXT NOT NULL,
            side TEXT NOT NULL CHECK(side IN ('yes', 'no')),
            entry_price REAL NOT NULL,
            exit_price REAL,
            contracts INTEGER NOT NULL,
            fee REAL NOT NULL,
            pnl REAL,
            notes TEXT
        );
        """
    )
    return connection


def _number(value: object) -> float | None:
    if value in (None, "", "null"):
        return None
    return float(value)


def fetch_markets(
    status: str = "open", limit: int = 1000, max_pages: int = 10, *, series_ticker: str | None = None
) -> list[MarketQuote]:
    quotes: list[MarketQuote] = []
    cursor: str | None = None
    for _ in range(max_pages):
        params: dict[str, object] = {"status": status, "limit": limit, "mve_filter": "exclude"}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor
        query = urllib.parse.urlencode(params)
        request = urllib.request.Request(f"{API_BASE}/markets?{query}", headers={"User-Agent": "volcast-kalshi-tracker/0.1"})
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.load(response)
        captured_at = _now()
        for market in payload.get("markets", []):
            quotes.append(
                MarketQuote(
                    ticker=market["ticker"],
                    title=market.get("title", ""),
                    yes_bid=_number(market.get("yes_bid_dollars")),
                    yes_ask=_number(market.get("yes_ask_dollars")),
                    no_bid=_number(market.get("no_bid_dollars")),
                    no_ask=_number(market.get("no_ask_dollars")),
                    volume=float(market.get("volume_fp") or 0),
                    open_interest=float(market.get("open_interest_fp") or 0),
                    close_time=market.get("close_time"),
                    captured_at=captured_at,
                )
            )
        cursor = payload.get("cursor") or None
        if not cursor:
            break
    return quotes


def record_activity(path: Path, rows: list[dict]) -> int:
    observed_at = _now()
    with closing(_connect(path)) as db, db:
        db.executemany(
            """INSERT INTO trader_activity (trader, ticker, kind, side, price, contracts, observed_at)
               VALUES (:trader, :ticker, :kind, :side, :price, :contracts, :observed_at)""",
            [dict(row, observed_at=observed_at) for row in rows],
        )
    return len(rows)


def record_leaderboard(path: Path, rows: list[dict[str, object]], source: str) -> int:
    observed_at = _now()
    with closing(_connect(path)) as db, db:
        db.executemany(
            """INSERT INTO leaderboard_observations
            (observed_at, period, category, rank, trader, profit, volume, predictions, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (observed_at, str(row.get("period", "weekly")), str(row.get("category", "all")),
                 row.get("rank"), str(row["trader"]), row.get("profit"), row.get("volume"),
                 row.get("predictions"), source)
                for row in rows
            ],
        )
    return len(rows)


def record_quotes(path: Path, quotes: list[MarketQuote]) -> int:
    with _connect(path) as db:
        db.executemany(
            """INSERT INTO market_snapshots
            (captured_at, ticker, title, yes_bid, yes_ask, no_bid, no_ask, volume, open_interest, close_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [(q.captured_at, q.ticker, q.title, q.yes_bid, q.yes_ask, q.no_bid, q.no_ask,
              q.volume, q.open_interest, q.close_time) for q in quotes],
        )
    return len(quotes)


def copy_pnl(entry_price: float, exit_price: float | None, contracts: int, side: str, fee: float) -> float | None:
    if exit_price is None:
        return None
    entry_value = entry_price * contracts
    exit_value = exit_price * contracts
    return round((exit_value - entry_value) - fee, 4) if side == "yes" else round((entry_value - exit_value) - fee, 4)


def show_summary(path: Path) -> None:
    with _connect(path) as db:
        leaders = db.execute(
            """SELECT trader, MAX(observed_at) observed_at, MAX(profit) profit, MAX(volume) volume
            FROM leaderboard_observations GROUP BY trader ORDER BY profit DESC LIMIT 20"""
        ).fetchall()
        snapshots = db.execute(
            """SELECT ticker, title, yes_ask, no_ask, volume, captured_at
            FROM market_snapshots ORDER BY captured_at DESC LIMIT 20"""
        ).fetchall()
    print("Top observed traders")
    for row in leaders:
        print(f"  {row['trader']}: profit={row['profit']} volume={row['volume']} observed={row['observed_at']}")
    print("\nLatest market snapshots")
    for row in snapshots:
        print(f"  {row['ticker']} | YES ask={row['yes_ask']} NO ask={row['no_ask']} volume={row['volume']} | {row['title']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="volcast kalshi", description="Track public Kalshi observations and quotes.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="action", required=True)
    fetch = sub.add_parser("snapshot", help="save current public market quotes")
    fetch.add_argument("--pages", type=int, default=10, help="maximum API pages to scan")
    fetch.add_argument("--min-volume", type=float, default=0)
    sub.add_parser("summary", help="show tracked traders and latest quotes")
    leader = sub.add_parser("leaderboard", help="import leaderboard rows from a JSON array")
    leader.add_argument("json_file", type=Path)
    leader.add_argument("--source", default="manual")
    return parser


def run(args: argparse.Namespace) -> int:
    if args.action == "snapshot":
        quotes = fetch_markets(limit=args.limit, max_pages=args.pages, series_ticker=getattr(args, "series", None))
        quotes = [quote for quote in quotes if quote.volume >= args.min_volume]
        print(f"Saved {record_quotes(args.db, quotes)} market snapshots to {args.db}")
        return 0
    if args.action == "leaderboard":
        rows = json.loads(args.json_file.read_text(encoding="utf-8"))
        print(f"Saved {record_leaderboard(args.db, rows, args.source)} leaderboard rows to {args.db}")
        return 0
    show_summary(args.db)
    return 0
