"""One rebalance, with no I/O.

Order of operations:

1. Funding penalty, inventory skew, EMA trend gate, adverse-entry filter.
2. Rank the surviving scores inside each venue.
3. Vol-target those ranks inside each venue.

The risk gate is an input, not something this function updates. A daily-loss
or drawdown halt returns a flat book (``flattened``). A cooldown or an
entry cap keeps names the book already holds and drops new ones, then
re-ranks only that held set. The DSL is not applied here; exits are
``volcast.fastcast.dsl.DslBook.mark``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..sizing import apply_turnover_penalty
from .config import FastcastConfig
from .correlation import apply_correlation_cap, apply_gross_cap, restore_dollar_neutrality
from .cost import adverse_entry_ok, apply_funding_penalty, apply_inventory_skew
from .ranking import rank_within_venues
from .risk import GateStatus, RiskSnapshot
from .sizing import size_within_venues
from .trend import apply_trend_gate

_HALT = {GateStatus.DAILY_HALT, GateStatus.DRAWDOWN_HALT}
_HOLD_ONLY = {GateStatus.COOLDOWN, GateStatus.ENTRY_CAP}


@dataclass(frozen=True)
class MarketState:
    """One cross-section, indexed by symbol."""

    mu: pd.Series
    sigma_h: pd.Series
    close: pd.Series
    ema: pd.Series
    mark: pd.Series
    signal_price: pd.Series
    funding_per_bar: pd.Series
    inventory: pd.Series
    current_weight: pd.Series


@dataclass(frozen=True)
class RebalancePlan:
    weights: pd.Series
    score: pd.Series
    rank: pd.Series
    blocked: tuple[str, ...]
    entries_allowed: bool
    gate_status: str
    flattened: bool


def filter_score(state: MarketState, cfg: FastcastConfig) -> pd.Series:
    """Expected return after cost discipline and the trend gate."""
    index = state.mu.index
    score = apply_funding_penalty(
        state.mu.astype(float),
        state.funding_per_bar,
        cfg.forecast.horizon_bars,
        enabled=cfg.cost.funding_penalty,
    )
    score = apply_inventory_skew(score, state.inventory, cfg.cost.inventory_skew)
    score = apply_trend_gate(score, state.close, state.ema)
    ok = adverse_entry_ok(score, state.signal_price, state.mark, cfg.cost.adverse_entry_bps)
    score = score.where(ok, 0.0)
    edge = float(cfg.cost.min_edge_rate)
    if edge > 0:
        score = score.where(score.abs() >= edge, 0.0)
    return score.reindex(index).fillna(0.0)


def plan_targets(
    state: MarketState,
    cfg: FastcastConfig,
    gate: RiskSnapshot,
    correlation: pd.DataFrame | None = None,
    volume_usd: pd.Series | None = None,
) -> RebalancePlan:
    index = state.mu.index
    for symbol in index:
        cfg.venue_of(str(symbol))
    venue = pd.Series({s: cfg.venue_of(str(s)) for s in index})
    score = filter_score(state, cfg)
    if volume_usd is not None and cfg.sizing.min_volume_usd > 0:
        vol = pd.to_numeric(volume_usd.reindex(index), errors="coerce")
        score = score.where(vol >= float(cfg.sizing.min_volume_usd), 0.0)
    blocked = tuple(str(s) for s in index if abs(float(state.mu.get(s, 0.0))) > 0 and abs(float(score.get(s, 0.0))) <= 1e-15)

    if gate.status in _HALT:
        zeros = pd.Series(0.0, index=index, dtype=float)
        return RebalancePlan(
            weights=zeros,
            score=score,
            rank=zeros,
            blocked=blocked,
            entries_allowed=False,
            gate_status=gate.status.value,
            flattened=True,
        )

    tradable = score.copy()
    if gate.status in _HOLD_ONLY:
        held = state.current_weight.reindex(index).fillna(0.0).abs() > 1e-15
        tradable = tradable.where(held, 0.0)

    ranked = rank_within_venues(tradable, venue)
    weights = size_within_venues(ranked, state.sigma_h, venue, cfg)
    if correlation is not None and cfg.sizing.max_correlation < 1:
        weights = apply_correlation_cap(weights, correlation, cfg.sizing.max_correlation)
        weights = restore_dollar_neutrality(weights)
    weights = apply_gross_cap(weights, cfg.sizing.max_gross)
    if cfg.sizing.max_turnover > 0:
        held = state.current_weight.reindex(index).fillna(0.0)
        weights = apply_turnover_penalty(held, weights, cfg.sizing.max_turnover)
    return RebalancePlan(
        weights=weights,
        score=score,
        rank=ranked,
        blocked=blocked,
        entries_allowed=gate.entries_allowed,
        gate_status=gate.status.value,
        flattened=False,
    )
