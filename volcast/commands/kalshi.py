"""Kalshi tracker command."""

from __future__ import annotations

from .. import kalshi_tracker


def run(args) -> int:
    if getattr(args, "db", None) is not None:
        args.db = args.db
    else:
        args.db = kalshi_tracker.DEFAULT_DB
    if args.action == "markout-ws":
        from .. import kalshi_markout_ws
        return kalshi_markout_ws.run(args)
    if args.action in {"markout", "markout-report"}:
        from .. import kalshi_markout
        return kalshi_markout.run(args)
    return kalshi_tracker.run(args)
