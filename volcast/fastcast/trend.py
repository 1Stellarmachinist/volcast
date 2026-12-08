"""EMA trend gate.

A long score passes only while close is at or above its EMA. A short score
passes only while close is at or below it. There is no EMA helper in
``volcast.indicators``; this one is the standard span EMA (adjust=False),
and a score whose EMA is not warmed up is set to zero rather than traded
against a partial average.
"""

from __future__ import annotations

import pandas as pd


def ema(close: pd.Series, span: int) -> pd.Series:
    if span < 2:
        raise ValueError("ema span must be >= 2")
    return close.astype(float).ewm(span=int(span), adjust=False, min_periods=int(span)).mean()


def apply_trend_gate(score: pd.Series, close: pd.Series, ema_value: pd.Series) -> pd.Series:
    px = pd.to_numeric(close.reindex(score.index), errors="coerce")
    trend = pd.to_numeric(ema_value.reindex(score.index), errors="coerce")
    signed = score.astype(float)
    long_ok = (signed > 0) & px.ge(trend)
    short_ok = (signed < 0) & px.le(trend)
    keep = (long_ok | short_ok) & trend.notna() & px.notna()
    return signed.where(keep, 0.0)
