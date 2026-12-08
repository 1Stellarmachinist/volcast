"""Same-sign correlation cap.

A long BTC and a long ETH are one bet when their returns move together.
A long and a short of two correlated names is the hedge the book is for,
so opposite signs are left alone. The weaker same-sign name is dropped,
then the heavier side is scaled down so the book is dollar-neutral again
without putting the dropped name back on.
"""

from __future__ import annotations

import pandas as pd

_DEAD = 1e-15


def apply_correlation_cap(weights: pd.Series, corr: pd.DataFrame, max_corr: float) -> pd.Series:
    """Zero the smaller same-sign weight when pairwise correlation exceeds ``max_corr``."""
    out = weights.astype(float).copy()
    if not 0 < float(max_corr) <= 1:
        raise ValueError("max_corr must be in (0, 1]")
    names = [str(s) for s in out.index if abs(float(out[s])) > _DEAD]
    names.sort(key=lambda s: abs(float(out[s])), reverse=True)
    kept: list[str] = []
    for name in names:
        sign = _sign(out[name])
        blocked = False
        for other in kept:
            if _sign(out[other]) != sign:
                continue
            value = _pair(corr, name, other)
            if value is not None and value > float(max_corr):
                blocked = True
                break
        if blocked:
            out[name] = 0.0
        else:
            kept.append(name)
    return out


def restore_dollar_neutrality(weights: pd.Series) -> pd.Series:
    """Scale the heavier side down. Names at zero stay at zero."""
    out = weights.astype(float).copy()
    long = float(out.clip(lower=0.0).sum())
    short = float((-out.clip(upper=0.0)).sum())
    if long <= _DEAD or short <= _DEAD:
        # One side only cannot be both the long and the short.
        return out * 0.0
    if long > short:
        scale = short / long
        out = out.where(out <= 0.0, out * scale)
    elif short > long:
        scale = long / short
        out = out.where(out >= 0.0, out * scale)
    return out


def apply_gross_cap(weights: pd.Series, max_gross: float) -> pd.Series:
    """Scale the book so the sum of absolute weights is at most ``max_gross``."""
    out = weights.astype(float)
    gross = float(out.abs().sum())
    cap = float(max_gross)
    if cap <= 0 or gross <= cap or gross <= _DEAD:
        return out
    return out * (cap / gross)


def _sign(value: float) -> int:
    if value > _DEAD:
        return 1
    if value < -_DEAD:
        return -1
    return 0


def _pair(corr: pd.DataFrame, left: str, right: str) -> float | None:
    if left not in corr.index or right not in corr.columns:
        return None
    value = corr.at[left, right]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number
