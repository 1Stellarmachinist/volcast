"""Vol-target a per-venue rank.

The scaling is ``volcast.sizing.target_positions``. Two differences from the
equity research backtest, both deliberate:

* Dollar neutrality is applied inside the venue. A crypto book that was
  neutral stays neutral after the quiet coins are scaled up; it is not
  re-centred against the stock perps.
* ``periods`` is the Fastcast bar count (15-minute, 24/7 by default), not
  the helper's 252-day equity default. Passing the wrong count silently
  mis-sizes every position.

A venue with fewer than two live names is flat. One name cannot be both
the long and the short.
"""

from __future__ import annotations

import pandas as pd

from ..signals import cross_sectional_weights
from ..sizing import target_positions
from .config import FastcastConfig


def size_within_venues(
    ranks: pd.Series,
    sigma_h: pd.Series,
    venue: pd.Series,
    cfg: FastcastConfig,
) -> pd.Series:
    ranks = ranks.astype(float)
    where = venue.reindex(ranks.index)
    sigma = pd.to_numeric(sigma_h.reindex(ranks.index), errors="coerce")
    parts: list[pd.Series] = []
    for name in pd.unique(where.to_numpy()):
        idx = where.index[where == name]
        # NaN means "filtered out". A rank of exactly 0 is still in the book:
        # rank_signal maps the weaker of two names to 0, and the dollar-neutral
        # projection is what makes that name the short.
        active = ranks.loc[idx].dropna()
        filled = pd.Series(0.0, index=idx, dtype=float)
        if len(active) >= 2:
            raw = cross_sectional_weights(
                active,
                max_weight=cfg.sizing.max_weight,
                dollar_neutral=True,
            )
            sized = target_positions(
                raw,
                sigma.loc[active.index],
                target_vol=cfg.sizing.target_vol,
                horizon=cfg.forecast.horizon_bars,
                max_weight=cfg.sizing.max_weight,
                periods=cfg.sizing.periods_per_year,
                dollar_neutral=True,
            )
            filled.loc[sized.index] = sized.astype(float)
        parts.append(filled)
    return pd.concat(parts).reindex(ranks.index).fillna(0.0)
