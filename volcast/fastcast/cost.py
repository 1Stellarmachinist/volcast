"""Fasttrade cost discipline applied to the expected-return score.

Three filters, all pure. None of them exist elsewhere in the library:
``fasttrade_runner`` only launches a local markout study.

Funding penalty
    ``score = mu - funding_per_bar * horizon``. ``funding_per_bar`` is the
    rate longs pay shorts over one bar. A positive rate makes the long less
    attractive and, because the book is ranked cross-sectionally, makes the
    short more attractive. Missing funding becomes NaN and the name drops
    out of the rank when the penalty is on. This repository does not ship a
    funding series; callers pass one or the name is not traded.

Adverse entry
    Do not chase. A long is refused when the mark is more than
    ``adverse_entry_bps`` above the price the signal was computed at. A
    short is refused when the mark is more than that far below it.

Inventory skew
    ``score = score - skew * inventory_weight``. A name the book is already
    long has to clear a higher bar to stay a long, and a name already short
    has to clear a higher bar to stay a short.
"""

from __future__ import annotations

import pandas as pd


def apply_funding_penalty(
    mu: pd.Series,
    funding_per_bar: pd.Series,
    horizon_bars: int,
    *,
    enabled: bool = True,
) -> pd.Series:
    score = mu.astype(float)
    if not enabled:
        return score
    rate = pd.to_numeric(funding_per_bar.reindex(score.index), errors="coerce")
    return score - rate * max(int(horizon_bars), 1)


def adverse_entry_ok(
    score: pd.Series,
    signal_price: pd.Series,
    mark: pd.Series,
    max_bps: float,
) -> pd.Series:
    """True where a non-zero score is still allowed to enter at ``mark``."""
    ref = pd.to_numeric(signal_price.reindex(score.index), errors="coerce")
    px = pd.to_numeric(mark.reindex(score.index), errors="coerce")
    move_bps = (px - ref) / ref * 10_000.0
    sign = score.astype(float)
    long_ok = (sign > 0) & (move_bps <= float(max_bps))
    short_ok = (sign < 0) & (move_bps >= -float(max_bps))
    finite = ref.gt(0) & px.gt(0) & move_bps.notna()
    return (long_ok | short_ok) & finite


def apply_inventory_skew(score: pd.Series, inventory: pd.Series, skew: float) -> pd.Series:
    held = pd.to_numeric(inventory.reindex(score.index), errors="coerce").fillna(0.0)
    return score.astype(float) - float(skew) * held


def funding_per_bar_from_window(
    window_rate: float,
    bar_minutes: int,
    *,
    window_hours: float = 8.0,
    cap: float = 0.02,
    deadband: float = 0.0001,
) -> float:
    """Convert one funding-window rate into the rate that accrues over one bar.

    ``window_rate`` is the 8-hour crypto print (longs pay when it is positive),
    not a rate that already belongs to ``bar_minutes``. Copying the window
    rate onto every bar overstates the cost by ``window / bar``. Rates inside
    the deadband are zero, matching Kalshi's crypto rule, and the result is
    clamped to the per-window cap before it is pro-rated.
    """
    if isinstance(bar_minutes, bool) or not isinstance(bar_minutes, int) or bar_minutes <= 0:
        raise ValueError("bar_minutes must be a positive int")
    if window_hours <= 0:
        raise ValueError("window_hours must be positive")
    try:
        rate = float(window_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("window_rate must be finite") from exc
    if rate != rate or rate in (float("inf"), float("-inf")):
        raise ValueError("window_rate must be finite")
    if abs(rate) < float(deadband):
        rate = 0.0
    cap = abs(float(cap))
    if rate > cap:
        rate = cap
    elif rate < -cap:
        rate = -cap
    window_minutes = float(window_hours) * 60.0
    return rate * (float(bar_minutes) / window_minutes)
