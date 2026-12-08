"""Rank each venue on its own.

``volcast.ranking`` answers a different question (did a small-cap score have
any historical lift?) and is not used here. The transform that turns a
cross-section into a signed rank is ``volcast.signals.rank_signal``.

Crypto and xyz are ranked separately. A stock perp with a large expected
return does not change the rank of a coin. Names whose filtered score is
zero are left at zero and are not part of the percentile, so a filtered
name does not sit in the middle of the book and pick up a weight.

``rank_signal`` is a percentile. A venue with a single non-zero score ranks
that name at +1 regardless of sign; the sizer then refuses a one-name book,
because "long the strongest and short the weakest" needs both.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..signals import rank_signal

_DEAD = 1e-15


def rank_within_venues(score: pd.Series, venue: pd.Series) -> pd.Series:
    """Percentile rank in [-1, 1] inside each venue.

    Names with a zero score were filtered out and come back as NaN, so the
    sizer does not treat them as the middle of the book. A name that
    ``rank_signal`` itself maps to 0 (the lower of a two-name book lands on
    the 50th percentile) stays 0 and is still in the cross-section: dollar
    neutrality is what turns that pair into a long and a short.
    """
    score = score.astype(float)
    where = venue.reindex(score.index)
    if bool(where.isna().any()):
        missing = [str(s) for s in score.index[where.isna()]]
        raise ValueError(f"no venue for {missing[0]}")

    parts: list[pd.Series] = []
    for name in pd.unique(where.to_numpy()):
        idx = where.index[where == name]
        block = score.loc[idx]
        active = block[block.abs() > _DEAD]
        filled = pd.Series(np.nan, index=idx, dtype=float)
        if not active.empty:
            filled.loc[active.index] = rank_signal(active).astype(float)
        parts.append(filled)
    return pd.concat(parts).reindex(score.index)
