"""volcast command line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .commands import _args


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="volcast",
        description="Short-horizon volatility forecasting and net-of-cost strategy research.",
    )
    p.add_argument("--version", action="version", version=f"volcast {__version__}")
    p.add_argument("-c", "--config", default=None, help="path to a TOML config")
    p.add_argument("--engine", default=None, choices=["drift", "chronos"], help="forecast engine")

    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("forecast", help="print a forecast table")
    _args.add_common(f)
    f.add_argument("--top", type=int, default=None)
    f.set_defaults(func=_args.dispatch, handler="forecast")

    s = sub.add_parser("screen", help="rank the universe by features")
    _args.add_common(s)
    s.add_argument("--top", type=int, default=None)
    s.set_defaults(func=_args.dispatch, handler="screen")

    b = sub.add_parser("strat", help="run a vol-targeted cross-sectional backtest")
    _args.add_common(b)
    b.add_argument("--target-vol", type=float, default=None)
    b.add_argument("--cost-bps", type=float, default=None)
    b.add_argument("--test-days", type=int, default=None)
    b.add_argument("--rebalance", type=int, default=None)
    b.add_argument("--no-neutral", action="store_true")
    b.set_defaults(func=_args.dispatch, handler="strat")

    c = sub.add_parser("cs", help="cross-sectional weights for the latest bar")
    _args.add_common(c)
    c.set_defaults(func=_args.dispatch, handler="cs")

    g = sub.add_parser("pick", help="rank small caps and say whether the ranking works")
    _args.add_common(g)
    g.add_argument("--top", type=int, default=None)
    g.add_argument("--no-fundamentals", action="store_true",
                   help="skip the current-snapshot fundamentals fetch")
    g.add_argument("--evaluate", action="store_true",
                   help="also measure whether the ranking predicted anything")
    g.set_defaults(func=_args.dispatch, handler="growth")

    sp = sub.add_parser("subpenny", help="volume/MA breakout scan for sub-$1 OTC names")
    _args.add_common(sp)
    sp.add_argument("--top", type=int, default=20)
    sp.add_argument("--rvol", type=float, default=1.5, help="min relative volume")
    sp.add_argument("--above-ma20", action="store_true", help="only names above MA20")
    sp.set_defaults(func=_args.dispatch, handler="subpenny")

    cont = sub.add_parser("continuation", help="do sub-penny breakouts actually continue?")
    _args.add_common(cont)
    cont.add_argument("--rvol", type=float, default=3.0)
    cont.add_argument("--min-events", type=int, default=20)
    cont.set_defaults(func=_args.dispatch, handler="followthrough")

    a = sub.add_parser("alpaca", help="measure real spreads via Alpaca (needs API keys)")
    _args.add_common(a)
    a.add_argument("--top", type=int, default=None)
    a.add_argument("--days", type=int, default=400,
                   help="trading days of history (ranking needs >=200)")
    a.add_argument("--universe", action="store_true", help="check symbols against Alpaca tradable list")
    a.set_defaults(func=_args.dispatch, handler="alpaca")

    k = sub.add_parser("kalshi", help="track public Kalshi observations and market quotes")
    k.add_argument("--db", type=Path, default=None, help="SQLite database path")
    k_sub = k.add_subparsers(dest="action", required=True)
    k_snapshot = k_sub.add_parser("snapshot", help="save current public market quotes")
    k_snapshot.add_argument("--limit", type=int, default=1000)
    k_snapshot.add_argument("--pages", type=int, default=10)
    k_snapshot.add_argument("--min-volume", type=float, default=0)
    k_snapshot.add_argument("--series", help="restrict the snapshot to a Kalshi series ticker")
    k_sub.add_parser("summary", help="show tracked traders and latest quotes")
    k_leader = k_sub.add_parser("leaderboard", help="import leaderboard rows from a JSON array")
    k_leader.add_argument("json_file", type=Path)
    k_leader.add_argument("--source", default="manual")
    k_markout = k_sub.add_parser("markout", help="collect and report public-trade markouts")
    k_markout.add_argument("--duration", type=int, default=300, help="collection seconds")
    k_markout.add_argument("--interval", type=float, default=5.0, help="seconds between public-trade samples")
    k_markout.add_argument("--max-tickers", type=int, default=50)
    k_sub.add_parser("markout-report", help="resolve matured markouts and print the report")
    k_ws = k_sub.add_parser("markout-ws", help="collect synchronized markouts from Kalshi WebSocket")
    k_ws.add_argument("--duration", type=int, default=900, help="collection seconds")
    k_ws.add_argument("--markets", type=int, default=50, help="number of liquid markets")
    k_ws.add_argument("--api-key", help="Kalshi API key ID, or use VOLCAST_KALSHI_API_KEY")
    k_ws.add_argument("--private-key", type=Path, help="PEM path, or use VOLCAST_KALSHI_PRIVATE_KEY_PATH")
    k.set_defaults(func=_args.dispatch, handler="kalshi")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from .commands import alpaca as cmd_alpaca
    from .commands import cs as cmd_cs
    from .commands import followthrough as cmd_followthrough
    from .commands import forecast as cmd_forecast
    from .commands import ft as cmd_ft
    from .commands import growth as cmd_growth
    from .commands import kalshi as cmd_kalshi
    from .commands import screen as cmd_screen
    from .commands import strat as cmd_strat
    from .commands import subpenny as cmd_subpenny

    handlers = {
        "forecast": cmd_forecast.run,
        "screen": cmd_screen.run,
        "strat": cmd_strat.run,
        "cs": cmd_cs.run,
        "growth": cmd_growth.run,
        "kalshi": cmd_kalshi.run,
        "alpaca": cmd_alpaca.run,
        "subpenny": cmd_subpenny.run,
        "followthrough": cmd_followthrough.run,
        "ft": cmd_ft.run,
    }
    fn = handlers.get(args.handler)
    if fn is None:
        parser.error(f"unknown command {args.handler}")
        return 2
    return int(fn(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
