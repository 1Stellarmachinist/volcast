"""Research endpoints: the fasttrade measurement suite, read-only.

These expose what was measured rather than what is hoped for. Every number comes
from a file on disk under ``C:/Users/Daniel/fasttrade/live/out``; nothing here
places an order, needs a Kalshi key, or performs network I/O. If the files are
absent the endpoints say so instead of raising.

Mounted at /api/research/*.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/research", tags=["research"])

# Where the Node tools write. Overridable so the app can run without the repo.
FASTTRADE_OUT = Path(
    __import__("os").environ.get("FASTTRADE_OUT", r"C:\Users\Daniel\fasttrade\live\out")
)


def _read_jsonl(name: str) -> list[dict]:
    path = FASTTRADE_OUT / name
    if not path.is_file():
        return []
    rows: list[dict] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # a torn final line is normal for live writers
    except OSError:
        return []
    return rows


def _num(v, default=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if f == f and abs(f) != float("inf") else default


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def _bucket(mid: float) -> str:
    if mid < 0.05:
        return "00-05"
    if mid < 0.15:
        return "05-15"
    if mid < 0.35:
        return "15-35"
    if mid < 0.65:
        return "35-65"
    if mid < 0.85:
        return "65-85"
    if mid < 0.95:
        return "85-95"
    return "95-100"


@router.get("/status")
def status() -> dict:
    """What data exists on disk, so the UI can explain an empty dashboard."""
    files = {}
    for name in (
        "calibration.jsonl",
        "calibration-crypto.jsonl",
        "calibration-noncrypto.jsonl",
        "markout-obs.jsonl",
        "markout-trades.jsonl",
        "paper-fills.jsonl",
        "paper-equity.jsonl",
        "grid-mids.jsonl",
        "fastcast-fills.jsonl",
        "fastcast-equity.jsonl",
        "fastcast-health.jsonl",
        "fastcast-positions.json",
    ):
        p = FASTTRADE_OUT / name
        files[name] = {
            "present": p.is_file(),
            "bytes": p.stat().st_size if p.is_file() else 0,
        }
    return {
        "out_dir": str(FASTTRADE_OUT),
        "files": files,
        "any_data": any(f["present"] for f in files.values()),
    }


@router.get("/calibration")
def calibration(name: str = "calibration.jsonl") -> dict:
    """Calibration curve plus the tradeable subsets, held to settlement.

    The subset that matters is the mid range: if the market is calibrated there,
    there is no bias left to trade. Significance is clustered by EVENT, because
    every strike on one underlying move resolves together.
    """
    rows = _read_jsonl(name)
    if not rows:
        return {"observations": 0, "events": 0, "curve": [], "subsets": [],
                "note": f"no data in {name}"}

    curve = []
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        m = _num(r.get("mid"))
        if m is None:
            continue
        by_bucket[_bucket(m)].append(r)

    for b in ["00-05", "05-15", "15-35", "35-65", "65-85", "85-95", "95-100"]:
        rs = by_bucket.get(b, [])
        if not rs:
            continue
        imp = _mean([_num(r["mid"], 0) for r in rs])
        act = _mean([_num(r["outcome"], 0) for r in rs])
        curve.append({
            "bucket": b,
            "n": len(rs),
            "events": len({r.get("event") for r in rs}),
            "implied": round(imp, 4),
            "actual": round(act, 4),
            "gap": round(act - imp, 4),
            "brier": round(_mean([(_num(r["mid"], 0) - _num(r["outcome"], 0)) ** 2 for r in rs]), 5),
        })

    def clustered(values: list[float], keys: list[str]) -> dict:
        groups: dict[str, list[float]] = defaultdict(list)
        for v, k in zip(values, keys, strict=False):
            groups[k].append(v)
        per = [_mean(g) for g in groups.values()]
        n = len(per)
        m = _mean(per)
        se = (statistics.stdev(per) / (n ** 0.5)) if n > 1 else float("inf")
        t = (m / se) if se and se == se and se != float("inf") else 0.0
        return {"edge": round(m, 4), "t": round(t, 2), "n": len(values), "events": n}

    subsets = []
    longs = [r for r in rows if (_num(r.get("mid"), 1) or 1) < 0.15]
    if longs:
        s = clustered([_num(r.get("pnlNo"), 0) for r in longs], [r.get("event") for r in longs])
        s["label"] = "sell longshots <15c"
        subset_wrong(longs, s)
        subsets.append(s)
    mids = [r for r in rows if 0.15 <= (_num(r.get("mid"), 0) or 0) <= 0.85]
    if mids:
        imp = _mean([_num(r["mid"], 0) for r in mids])
        act = _mean([_num(r["outcome"], 0) for r in mids])
        key = "pnlYes" if act > imp else "pnlNo"
        s = clustered([_num(r.get(key), 0) for r in mids], [r.get("event") for r in mids])
        s["label"] = f"mid 15-85c ({'buy' if act > imp else 'sell'})"
        subsets.append(s)
    favs = [r for r in rows if (_num(r.get("mid"), 0) or 0) > 0.85]
    if favs:
        s = clustered([_num(r.get("pnlYes"), 0) for r in favs], [r.get("event") for r in favs])
        s["label"] = "buy favourites >85c"
        subsets.append(s)

    return {
        "observations": len(rows),
        "events": len({r.get("event") for r in rows}),
        "series": sorted({r.get("series") for r in rows if r.get("series")}),
        "brier": round(_mean([(_num(r["mid"], 0) - _num(r["outcome"], 0)) ** 2 for r in rows]), 5),
        "curve": curve,
        "subsets": subsets,
    }


def subset_wrong(rows: list[dict], s: dict) -> None:
    """Attach the count of outcomes that went the other way, which is the number
    that decides whether a tail strategy is real."""
    s["adverse"] = sum(1 for r in rows if _num(r.get("outcome"), 0) == 1)


@router.get("/markout")
def markout() -> dict:
    """Taker-side measurement: does the mid follow the aggressor?"""
    trades = [r for r in _read_jsonl("markout-trades.jsonl") if r.get("obsAt") and not r.get("block")]
    obs = _read_jsonl("markout-obs.jsonl")
    if not trades:
        return {"trades": 0, "note": "no markout data"}
    return {
        "trades": len(trades),
        "markets": len({r.get("ticker") for r in trades}),
        "snapshots": len(obs),
        "series": sorted({r.get("ticker", "")[:6] for r in trades}),
    }


@router.get("/paper")
def paper() -> dict:
    """Paper market-maker result, including the drawdown that makes it readable."""
    fills = _read_jsonl("paper-fills.jsonl")
    eq = [r for r in _read_jsonl("paper-equity.jsonl") if _num(r.get("equity")) is not None]
    if not eq:
        return {"fills": len(fills), "equity_samples": 0, "note": "no paper run yet"}

    vals = [(_num(r["at"]), _num(r["equity"], 0)) for r in eq if _num(r.get("at")) is not None]
    vals.sort()
    first = vals[0][1]
    last = vals[-1][1]
    peak = float("-inf")
    max_dd = 0.0
    for _, v in vals:
        peak = max(peak, v)
        max_dd = max(max_dd, peak - v)
    hours = (vals[-1][0] - vals[0][0]) / 3_600_000 if len(vals) > 1 else 0.0
    buys = [f for f in fills if f.get("side") == "buy"]
    sells = [f for f in fills if f.get("side") == "sell"]
    return {
        "fills": len(fills),
        "buys": len(buys),
        "sells": len(sells),
        "contracts": sum(int(_num(f.get("qty"), 0)) for f in fills),
        "equity_start": round(first, 4),
        "equity_end": round(last, 4),
        "net": round(last - first, 4),
        "max_drawdown": round(max_dd, 4),
        "hours": round(hours, 3),
        "per_hour": round((last - first) / hours, 4) if hours > 0 else None,
    }


# Two risk checks. A runner that misses one 15-minute pass is late; two is stale.
_FASTCAST_STALE = timedelta(minutes=30)
_FASTCAST_FILLS = "fastcast-fills.jsonl"
_FASTCAST_EQUITY = "fastcast-equity.jsonl"
_FASTCAST_HEALTH = "fastcast-health.jsonl"
_FASTCAST_POSITIONS = "fastcast-positions.json"


def _read_json_obj(name: str) -> dict | None:
    path = FASTTRADE_OUT / name
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _parse_time(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _fastcast_empty(note: str) -> dict:
    return {
        "empty": True,
        "paper": True,
        "equity_start": None,
        "equity_now": None,
        "net": None,
        "max_drawdown": None,
        "max_drawdown_pct": None,
        "fees": 0.0,
        "funding": 0.0,
        "trade_count": 0,
        "win_rate": None,
        "last_update": None,
        "stale": False,
        "stale_after_minutes": int(_FASTCAST_STALE.total_seconds() // 60),
        "out_dir": str(FASTTRADE_OUT),
        "note": note,
    }


@router.get("/fastcast/summary")
def fastcast_summary() -> dict:
    """Paper book headline. Stale means the runner has not written for 30 minutes."""
    equity_rows = [r for r in _read_jsonl(_FASTCAST_EQUITY) if _num(r.get("equity")) is not None]
    fills = _read_jsonl(_FASTCAST_FILLS)
    health_rows = _read_jsonl(_FASTCAST_HEALTH)
    snap = _read_json_obj(_FASTCAST_POSITIONS) or {}
    if not equity_rows and not fills and not health_rows and not snap:
        return _fastcast_empty(
            "No Fastcast paper run yet. Start it with: python -m volcast.fastcast.paper"
        )

    series = []
    for row in equity_rows:
        stamp = _parse_time(row.get("time"))
        equity = _num(row.get("equity"))
        if stamp is None or equity is None:
            continue
        series.append((stamp, equity))
    series.sort(key=lambda item: item[0])

    start = _num(snap.get("start_equity"))
    if start is None and series:
        start = series[0][1]
    now_equity = series[-1][1] if series else _num(snap.get("equity"))
    snap_time = _parse_time(snap.get("time"))
    snap_equity = _num(snap.get("equity"))
    if snap_equity is not None and snap_time is not None and (not series or snap_time >= series[-1][0]):
        now_equity = snap_equity

    peak = float("-inf")
    max_dd = 0.0
    max_dd_pct = 0.0
    for _, equity in series:
        peak = max(peak, equity)
        dd = peak - equity
        max_dd = max(max_dd, dd)
        if peak > 0:
            max_dd_pct = max(max_dd_pct, dd / peak)
    if snap_equity is not None and series:
        peak = max(peak, snap_equity)
        dd = peak - snap_equity
        max_dd = max(max_dd, dd)
        if peak > 0:
            max_dd_pct = max(max_dd_pct, dd / peak)

    closes = [f for f in fills if f.get("closed") and _num(f.get("realized")) is not None]
    wins = [f for f in closes if (_num(f.get("realized")) or 0) > 0]
    fees = sum(_num(f.get("fee"), 0) or 0 for f in fills)
    funding = _num(snap.get("funding_paid"))
    if funding is None and equity_rows:
        funding = _num(equity_rows[-1].get("funding_paid"), 0.0)
    funding = 0.0 if funding is None else funding

    times = [item[0] for item in series]
    times.extend(_parse_time(row.get("time")) for row in health_rows)
    if snap_time is not None:
        times.append(snap_time)
    times = [t for t in times if t is not None]
    last = max(times) if times else None
    stale = True if last is None else (datetime.now(timezone.utc) - last) > _FASTCAST_STALE
    net = None if start is None or now_equity is None else now_equity - start
    return {
        "empty": False,
        "paper": True,
        "equity_start": None if start is None else round(start, 4),
        "equity_now": None if now_equity is None else round(now_equity, 4),
        "net": None if net is None else round(net, 4),
        "max_drawdown": round(max_dd, 4) if series or snap_equity is not None else None,
        "max_drawdown_pct": round(max_dd_pct, 6) if series or snap_equity is not None else None,
        "fees": round(fees, 4),
        "funding": round(funding, 4),
        "trade_count": len(fills),
        "win_rate": round(len(wins) / len(closes), 4) if closes else None,
        "last_update": None if last is None else last.isoformat(),
        "stale": stale,
        "stale_after_minutes": int(_FASTCAST_STALE.total_seconds() // 60),
        "out_dir": str(FASTTRADE_OUT),
        "note": None,
    }


@router.get("/fastcast/positions")
def fastcast_positions() -> dict:
    """Open paper positions with ROE and the stop level. No resume blob."""
    snap = _read_json_obj(_FASTCAST_POSITIONS)
    if not snap:
        return {"time": None, "paper": True, "positions": [], "note": "No Fastcast paper run yet."}
    rows = snap.get("positions")
    return {
        "time": snap.get("time"),
        "paper": True,
        "equity": snap.get("equity"),
        "start_equity": snap.get("start_equity"),
        "gross": snap.get("gross"),
        "funding_paid": snap.get("funding_paid"),
        "fees_paid": snap.get("fees_paid"),
        "positions": rows if isinstance(rows, list) else [],
    }


@router.get("/fastcast/fills")
def fastcast_fills(limit: int = 50, offset: int = 0) -> dict:
    """Fills, newest first. ``limit`` is 1 to 500."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise HTTPException(status_code=400, detail="limit must be an integer from 1 to 500")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise HTTPException(status_code=400, detail="offset must be an integer >= 0")
    rows = list(reversed(_read_jsonl(_FASTCAST_FILLS)))
    return {
        "paper": True,
        "total": len(rows),
        "limit": limit,
        "offset": offset,
        "rows": rows[offset:offset + limit],
    }


@router.get("/fastcast/equity")
def fastcast_equity(limit: int = 1500) -> dict:
    """Equity series, oldest first. Long runs keep the most recent points."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise HTTPException(status_code=400, detail="limit must be an integer >= 1")
    limit = min(limit, 5000)
    rows = [r for r in _read_jsonl(_FASTCAST_EQUITY) if _num(r.get("equity")) is not None]
    total = len(rows)
    if total > limit:
        rows = rows[-limit:]
    return {"paper": True, "total": total, "points": rows}


@router.get("/fastcast/health")
def fastcast_health() -> dict:
    """Latest leg health and the risk gate. The resume blob stays on disk."""
    rows = _read_jsonl(_FASTCAST_HEALTH)
    if not rows:
        return {
            "time": None,
            "paper": True,
            "legs": [],
            "risk_gate": None,
            "min_observations": 14,
            "flat_reason": (
                "No Fastcast paper run yet. Once the runner starts, the book stays "
                "flat until a leg has 14 scored holds. Those holds are scored from "
                "prices, so it does not trade just to fill the window."
            ),
            "chronos": None,
            "positions": 0,
            "note": "No Fastcast paper run yet.",
        }
    last = dict(rows[-1])
    last.pop("state", None)
    last["paper"] = True
    return last


@router.get("/drift")
def drift() -> dict:
    """Unconditional mid drift: how far the price wanders with no trade at all."""
    grid = _read_jsonl("grid-mids.jsonl")
    if not grid:
        return {"samples": 0, "note": "no grid data"}
    by_market: dict[str, list[dict]] = defaultdict(list)
    for r in grid:
        by_market[r.get("tk")].append(r)
    for v in by_market.values():
        v.sort(key=lambda x: x.get("at") or 0)

    out = []
    for h in (15_000, 30_000, 60_000):
        diffs = []
        for series in by_market.values():
            for i, r in enumerate(series):
                target = (r.get("at") or 0) + h
                nxt = next((s for s in series[i + 1:] if (s.get("at") or 0) >= target), None)
                if not nxt:
                    continue
                a, b = _num(r.get("mid")), _num(nxt.get("mid"))
                if a is None or b is None:
                    continue
                diffs.append(abs(b - a) * 100)
        if diffs:
            out.append({
                "horizon_s": h // 1000,
                "pairs": len(diffs),
                "mean_abs_cents": round(_mean(diffs), 3),
                "pct_moved": round(100 * sum(1 for d in diffs if d > 0) / len(diffs), 1),
            })
    spreads = [x for x in (_num(r.get("spread")) for r in grid) if x is not None]
    return {
        "samples": len(grid),
        "markets": len(by_market),
        "mean_spread_cents": round(_mean(spreads), 3),
        "half_spread_cents": round(_mean(spreads) / 2, 3),
        "horizons": out,
    }


@router.get("/summary")
def summary() -> dict:
    """One object the dashboard header can render without four requests."""
    return {"status": status(), "calibration": calibration(), "paper": paper(), "drift": drift()}


@router.get("/file/{name}")
def raw_file(name: str) -> dict:
    """Raw rows for one file, capped so a large jsonl cannot stall the UI."""
    safe = Path(name).name                     # no path traversal
    if not safe.endswith(".jsonl"):
        raise HTTPException(status_code=400, detail="only .jsonl is served here")
    rows = _read_jsonl(safe)
    return {"name": safe, "total": len(rows), "rows": rows[-500:]}
