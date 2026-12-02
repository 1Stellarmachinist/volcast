"""Find where the counterparties are actually weaker.

The premise: nothing in the research says the machinery is wrong. Every loss was
in a category where the price was already right. So the question is not "can we
compute more precisely" -- it is "where is the marginal participant less precise
than we are".

THE ASYMMETRY THAT MATTERS
--------------------------
Crypto hourly markets are dominated by market makers running the same volatility
models we built. Competing there is competing on their turf. But Kalshi lists
thousands of markets where the price is set by whoever happens to have an opinion:
release dates, award shows, weather, niche sports, corporate one-offs.

For those, an outside information source (a domain expert, or simply someone who
reads the primary source) can be genuinely better than the median trader. That is
the only kind of edge that survives fees, because it does not depend on speed.

WHAT THIS SCREENS ON
--------------------
Not "which markets are volatile". It scores each series on properties that
correlate with weak counterparties and tradeable size:

  edge_type      - is there an external source a retail trader could read?
  quantifiable   - does the outcome have a public, checkable record?
  depth          - can a small order fill without moving the book?
  frequency      - does it repeat, so a sample can be built?
  competition    - is the price already arbitraged by professionals?

Only `quantifiable` + `depth` + `frequency` are measurable from the API. The other
two are judgement and are marked as such -- guessing them would be exactly the
kind of unmeasured claim the rest of this project exists to avoid.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BASE = "https://api.elections.kalshi.com/trade-api/v2"

# Categories where the counterparty is plausibly a hobbyist rather than a market
# maker. Judgement, not measurement -- the score treats this as one input among
# several and reports it separately so it can be argued with.
WEAKER_COUNTERPARTY = {
    "Entertainment": 0.9,
    "Culture": 0.9,
    "Weather": 0.8,
    "Science and Technology": 0.7,
    "World": 0.7,
    "Economics": 0.6,
    "Politics": 0.5,
    "Companies": 0.5,
    "Financials": 0.4,
    "Sports": 0.4,
    "Crypto": 0.1,
}

# Categories where a retail trader can plausibly consult the primary source.
EXTERNAL_SOURCE = {
    "Weather": 0.95,       # NWS/NOAA forecasts are free and precise
    "Entertainment": 0.7,  # release dates, box office, awards
    "Science and Technology": 0.6,
    "Economics": 0.7,      # BLS/BEA releases are scheduled and public
    "Companies": 0.6,      # earnings dates, filings
    "Politics": 0.5,
    "Sports": 0.4,
    "Crypto": 0.2,         # already efficient
}


@dataclass
class SeriesScreen:
    ticker: str
    title: str
    category: str
    frequency: str
    fee_type: str
    n_markets: int = 0
    n_open: int = 0
    median_volume: float = 0.0
    median_open_interest: float = 0.0
    median_spread_cents: float | None = None
    weak_counterparty: float = 0.0
    external_source: float = 0.0
    score: float = 0.0
    notes: list[str] = field(default_factory=list)


def _fmt_cents(dollars: float | None) -> float | None:
    if dollars is None or not math.isfinite(dollars):
        return None
    return float(dollars) * 100.0


def _median(xs: list[float]) -> float:
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return float(np.median(xs)) if xs else 0.0


def fetch_series(limit: int = 2000) -> list[dict]:
    import httpx

    out: list[dict] = []
    cursor = None
    while len(out) < limit:
        params = {"limit": 200}
        if cursor:
            params["cursor"] = cursor
        r = httpx.get(f"{BASE}/series", params=params, timeout=30.0)
        if r.status_code != 200:
            break
        d = r.json()
        out.extend(d.get("series") or [])
        cursor = d.get("cursor")
        if not cursor:
            break
        time.sleep(0.15)
    return out[:limit]


def fetch_markets_for_series(series: str, limit: int = 200) -> list[dict]:
    """Open markets for a series, newest first."""
    import httpx

    try:
        r = httpx.get(
            f"{BASE}/markets",
            params={"series_ticker": series, "status": "open", "limit": limit},
            timeout=25.0,
        )
        if r.status_code != 200:
            return []
        return r.json().get("markets") or []
    except Exception:
        return []


def screen_series(max_series: int = 60, per_series: int = 100) -> list[SeriesScreen]:
    raw = fetch_series(limit=max_series * 3)

    # Prefer series that actually trade: Kalshi lists thousands of one-offs.
    seen = 0
    out: list[SeriesScreen] = []
    for s in raw:
        if seen >= max_series:
            break
        ticker = s.get("ticker")
        if not ticker:
            continue
        cat = s.get("category") or "Unknown"

        markets = fetch_markets_for_series(ticker, limit=per_series)
        if not markets:
            continue

        vols = [market_volume(m) for m in markets]
        ois = [market_open_interest(m) for m in markets]
        spreads = []
        for m in markets:
            sp = market_spread_cents(m)
            if sp is not None:
                spreads.append(sp)

        row = SeriesScreen(
            ticker=ticker,
            title=(s.get("title") or "")[:70],
            category=cat,
            frequency=s.get("frequency") or "",
            fee_type=s.get("fee_type") or "",
            n_markets=len(markets),
            n_open=sum(1 for m in markets if m.get("status") == "open"),
            median_volume=_median(vols),
            median_open_interest=_median(ois),
            median_spread_cents=_median(spreads) if spreads else None,
            weak_counterparty=WEAKER_COUNTERPARTY.get(cat, 0.3),
            external_source=EXTERNAL_SOURCE.get(cat, 0.3),
        )
        row.score = _score(row)
        out.append(row)
        seen += 1
        time.sleep(0.1)

    out.sort(key=lambda r: r.score, reverse=True)
    return out


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _field(m: dict, *names: str) -> float:
    """Read the first present field from a market record.

    Kalshi migrated to *_fp / *_dollars names (volume_fp, open_interest_fp,
    yes_bid_dollars) while the older int-cent names still appear on some records.
    Reading only the old names returned zero for every market -- which looks like
    "no liquidity anywhere" rather than a schema change. Same class of bug as the
    archived-market field rename recorded in the research brief.
    """
    for n in names:
        if n in m and m[n] is not None and m[n] != "":
            try:
                return float(m[n])
            except (TypeError, ValueError):
                continue
    return 0.0


def market_volume(m: dict) -> float:
    return _field(m, "volume_fp", "volume", "volume_24h_fp", "volume_24h")


def market_open_interest(m: dict) -> float:
    return _field(m, "open_interest_fp", "open_interest")


def market_spread_cents(m: dict) -> float | None:
    """YES spread in cents, tolerating both the dollars and int-cent schemas."""
    bid_d = _field(m, "yes_bid_dollars")
    ask_d = _field(m, "yes_ask_dollars")
    if bid_d > 0 and ask_d > 0 and ask_d > bid_d:
        return (ask_d - bid_d) * 100.0
    bid_c = _field(m, "yes_bid")
    ask_c = _field(m, "yes_ask")
    if bid_c > 0 and ask_c > 0 and ask_c > bid_c:
        return ask_c - bid_c
    return None


def _score(r: SeriesScreen) -> float:
    """0-100. Deliberately rewards tradeability as much as softness.

    A market with weak counterparties and no depth is untradeable, so liquidity is
    a gate rather than a bonus: below a floor the score collapses regardless.
    """
    score = 0.0
    score += r.weak_counterparty * 30.0
    score += r.external_source * 25.0

    # Liquidity gate. Median volume under ~50 contracts means a 20-lot is the
    # whole book; over ~500 means a small order is invisible.
    vol = r.median_volume
    if vol >= 500:
        score += 25.0
    elif vol >= 100:
        score += 15.0
    elif vol >= 20:
        score += 6.0
    else:
        score -= 18.0
        r.notes.append("volume too thin")

    # Repeatability: a one-off event gives one observation, which proves nothing.
    if r.frequency in ("hourly", "daily", "weekly"):
        score += 12.0
    elif r.frequency in ("monthly", "custom"):
        score += 5.0
    else:
        score -= 4.0
        r.notes.append("one-off: no sample")

    # A tight spread means professionals are present and the price is contested.
    sp = r.median_spread_cents
    if sp is not None:
        if sp <= 2:
            score -= 6.0
            r.notes.append("tight spread: pros already there")
        elif sp >= 5:
            score += 4.0
            r.notes.append("wide spread: no market maker")

    if r.fee_type and r.fee_type != "quadratic":
        r.notes.append(f"fee_type={r.fee_type}")

    return round(float(min(max(score, 0.0), 100.0)), 1)


def save(rows: list[SeriesScreen], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps([r.__dict__ for r in rows], indent=1),
        encoding="utf-8",
    )
    return p
