"""Cross-sectional score from momentum, reversal, and an optional Chronos leg.

Each leg is an expected log-return over the next signal hold, scaled from
its lookback so a 7-day move is not treated as a 1-day move. A leg whose
health weight is 0 contributes nothing. With every leg off, the score is 0
and the book is flat.

Chronos is optional. Pass its expected log-return over the hold, already
summed across the horizon, or pass nothing. Funding is not an input here.
It stays a cost in ``filter_score``, because a single funding rate copied
onto every bar taught the model nothing and a per-bar history belongs in
the penalty, where the sign is an accounting identity.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import FastcastConfig
from .health import ForecastHealth


def lookback_expected_return(
    closes: pd.DataFrame,
    lookback_bars: int,
    hold_bars: int,
    *,
    sign: float = 1.0,
) -> pd.Series:
    """Expected log-return over the next ``hold_bars``, extrapolated from ``lookback_bars``.

    Uses only the last row and the row ``lookback_bars`` before it. A name
    without both prices, or with a non-positive price, is NaN.
    """
    if isinstance(lookback_bars, bool) or not isinstance(lookback_bars, int) or lookback_bars < 1:
        raise ValueError("lookback_bars must be an int >= 1")
    if isinstance(hold_bars, bool) or not isinstance(hold_bars, int) or hold_bars < 1:
        raise ValueError("hold_bars must be an int >= 1")
    if not isinstance(closes, pd.DataFrame) or closes.empty:
        raise ValueError("closes must be a non-empty DataFrame")
    if len(closes) <= lookback_bars:
        return pd.Series(np.nan, index=closes.columns, dtype=float)
    last = pd.to_numeric(closes.iloc[-1], errors="coerce")
    prev = pd.to_numeric(closes.iloc[-1 - lookback_bars], errors="coerce")
    ok = last.gt(0) & prev.gt(0)
    raw = np.log(last.where(ok) / prev.where(ok))
    scale = float(hold_bars) / float(lookback_bars) * float(sign)
    out = raw * scale
    return out.where(np.isfinite(out.to_numpy(dtype=float)))


def build_signal(
    closes: pd.DataFrame,
    cfg: FastcastConfig,
    health: ForecastHealth,
    chronos_mu: pd.Series | None = None,
) -> pd.Series:
    """Blend the healthy legs into one expected-return cross-section.

    The result is indexed by symbol. NaN means that name had no usable
    price history on a leg that was on. An all-zero series means no leg is
    healthy. ``filter_score`` still applies the funding penalty, the fee
    hurdle, the trend gate, and the adverse-entry rule.
    """
    hold = cfg.rebalance.signal_interval_bars
    parts: list[pd.Series] = []
    if health.weight("momentum") > 0:
        parts.append(
            lookback_expected_return(
                closes,
                cfg.ensemble.momentum_lookback_bars,
                hold,
                sign=1.0,
            )
        )
    if health.weight("reversal") > 0:
        parts.append(
            lookback_expected_return(
                closes,
                cfg.ensemble.reversal_lookback_bars,
                hold,
                sign=-1.0,
            )
        )
    if chronos_mu is not None and health.weight("chronos") > 0:
        aligned = pd.to_numeric(chronos_mu.reindex(closes.columns), errors="coerce")
        parts.append(aligned.astype(float))
    if not parts:
        return pd.Series(0.0, index=closes.columns, dtype=float)
    stacked = pd.concat(parts, axis=1)
    # A name missing on every active leg stays missing. A name present on
    # some legs is the mean of those legs, not diluted by the missing ones.
    return stacked.mean(axis=1, skipna=True)


def leg_prediction(score: pd.Series) -> float:
    """One number a health record can score: the cross-sectional mean of the leg.

    The controller should prefer the per-name realized return of the names
    the leg wanted. This helper is the book-level fallback when only one
    pooled record is kept per hold.
    """
    values = pd.to_numeric(score, errors="coerce").dropna()
    if values.empty:
        return 0.0
    mean = float(values.mean())
    if not math.isfinite(mean):
        return 0.0
    return mean
