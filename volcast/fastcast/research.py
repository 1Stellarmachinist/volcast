"""Delayed, costed book returns for a weight path.

The position that earns bar ``t`` is the weight chosen at ``t-1``. The fee
is charged on the turnover that happens when the weight is set, so a round
trip pays the fee twice. Funding is a per-bar rate already aligned to the
return index: longs pay a positive rate. This is the accounting used for
the Kalshi hourly study. It does not fetch data.
"""

from __future__ import annotations

import pandas as pd


def delayed_net_returns(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    fee_rate: float,
    funding: pd.DataFrame | None = None,
) -> pd.Series:
    """Net simple return of a delayed book, one number per bar."""
    if not isinstance(weights, pd.DataFrame) or not isinstance(returns, pd.DataFrame):
        raise ValueError("weights and returns must be DataFrames")
    weights = weights.astype(float).reindex(returns.index).fillna(0.0)
    returns = returns.astype(float).reindex(columns=weights.columns)
    held = weights.shift(1).fillna(0.0)
    turnover = weights.diff().abs().sum(axis=1)
    if len(weights):
        turnover.iloc[0] = float(weights.iloc[0].abs().sum())
    cost = turnover.fillna(0.0) * float(fee_rate)
    gross = (held * returns.fillna(0.0)).sum(axis=1)
    if funding is None:
        paid = 0.0
    else:
        aligned = funding.astype(float).reindex(index=weights.index, columns=weights.columns).fillna(0.0)
        paid = (held * aligned).sum(axis=1)
    return gross - cost - paid
