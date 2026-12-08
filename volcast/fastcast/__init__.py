"""Fastcast: 15-minute cross-sectional book on a Chronos-3 close forecast.

The risk gate and the two-phase DSL ratchet are executable state machines.
Forecasting, cost filters, the per-venue rank, and vol targeting are wired
through the existing library where it already does the job, and the Chronos-3
call itself is injected so this package never imports torch.

Importing this package does not import ``chronos`` or ``torch``.
"""

from __future__ import annotations

from .config import FastcastConfig, FastcastConfigError, load_fastcast_config
from .dsl import DslBook, DslConfig, DslPhase, DslState, ExitReason, RatchetTier, Side
from .risk import GateStatus, RiskGate, RiskGateError, RiskLimits, RiskSnapshot

__all__ = [
    "DslBook",
    "DslConfig",
    "DslPhase",
    "DslState",
    "ExitReason",
    "FastcastConfig",
    "FastcastConfigError",
    "GateStatus",
    "RatchetTier",
    "RiskGate",
    "RiskGateError",
    "RiskLimits",
    "RiskSnapshot",
    "Side",
    "load_fastcast_config",
]
