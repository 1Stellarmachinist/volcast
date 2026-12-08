"""Crypto vol annualization.

Equity research uses 252 sessions. Crypto perps trade 24/7, so the year is
365 days of the bar you actually measured. Passing 365 for 4-hour bars
treats each bar as a day and understates vol by ``sqrt(6)``, which sizes
every position too large. ``crypto_periods_per_year`` is the count Fastcast
will accept.
"""

from __future__ import annotations

import math

# 365 * 24 * 60. Not 365.25, and not the 252-session equity year.
_MINUTES_PER_YEAR = 365 * 24 * 60


def crypto_periods_per_year(bar_minutes: int) -> int:
    """How many bars of ``bar_minutes`` fit in a 365-day 24/7 year.

    15-minute -> 35040, 60-minute -> 8760, 4-hour -> 2190, 1-day -> 365.
    """
    if isinstance(bar_minutes, bool) or not isinstance(bar_minutes, int) or bar_minutes <= 0:
        raise ValueError("bar_minutes must be a positive int")
    if _MINUTES_PER_YEAR % bar_minutes != 0:
        raise ValueError(f"bar_minutes={bar_minutes} does not divide a 365-day year evenly")
    return _MINUTES_PER_YEAR // bar_minutes


def annualized_vol(sigma_h: float, horizon_bars: int, bar_minutes: int) -> float:
    """Annualize a horizon volatility.

    ``sigma_h`` is the standard deviation of the return over ``horizon_bars``
    bars of ``bar_minutes`` each, not the volatility of one day and not the
    volatility of one bar unless ``horizon_bars`` is 1.
    """
    if isinstance(horizon_bars, bool) or not isinstance(horizon_bars, int) or horizon_bars < 1:
        raise ValueError("horizon_bars must be an int >= 1")
    try:
        sigma = float(sigma_h)
    except (TypeError, ValueError) as exc:
        raise ValueError("sigma_h must be finite") from exc
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma_h must be finite and >= 0")
    periods = crypto_periods_per_year(bar_minutes)
    return sigma * math.sqrt(periods / horizon_bars)
