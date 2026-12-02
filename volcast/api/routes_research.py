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
