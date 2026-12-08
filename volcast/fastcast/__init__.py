"""Fastcast: crypto cross-sectional book on Kalshi perpetual futures.

The risk gate and the two-phase DSL ratchet are executable state machines.
The alpha is an ensemble of 7-day momentum, 3-day reversal, and an optional
Chronos-3 expected return, each behind a health gate. Forecasting, cost
filters, the per-venue rank, and vol targeting are wired through this
package. The Chronos-3 call itself is injected so importing this package
never imports ``chronos`` or ``torch``.

The loaded profile refreshes the signal every 24 hourly bars and runs the
stops every 15 minutes. ``DslConfig()`` with no arguments still builds the
original 4 percentage-point ratchet; ``load_fastcast_config`` uses the
wider crypto ladder.
"""

from __future__ import annotations

from .annualize import annualized_vol, crypto_periods_per_year
from .config import FastcastConfig, FastcastConfigError, load_fastcast_config
from .dsl import DslBook, DslConfig, DslPhase, DslState, ExitReason, RatchetTier, Side, crypto_tiers
from .ensemble import build_signal
from .health import ForecastHealth
from .risk import GateStatus, RiskGate, RiskGateError, RiskLimits, RiskSnapshot
from .universe import KALSHI_CRYPTO_PERPS

__all__ = [
    "DslBook",
    "DslConfig",
    "DslPhase",
    "DslState",
    "ExitReason",
    "FastcastConfig",
    "FastcastConfigError",
    "ForecastHealth",
    "GateStatus",
    "KALSHI_CRYPTO_PERPS",
    "RatchetTier",
    "RiskGate",
    "RiskGateError",
    "RiskLimits",
    "RiskSnapshot",
    "Side",
    "annualized_vol",
    "build_signal",
    "crypto_periods_per_year",
    "crypto_tiers",
    "load_fastcast_config",
]
