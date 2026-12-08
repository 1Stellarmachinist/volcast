"""Two-phase dollar stop for one position.

ROE is the directional price return times leverage::

    roe = side_sign * (mark / entry - 1) * leverage

With the default leverage of 1, ROE is the price return. A short's ROE is
positive when the mark falls.

Phase 1. The only price stop is the hard stop at ``hard_stop_roe`` (default
-15%). The position is otherwise held.

Phase 2. The ratchet arms once peak ROE reaches ``arm_roe`` (default +8%)
and never returns to phase 1. Five tiers, configurable, lock a rising
fraction of that peak. The defaults step the lock from 30% to 85%::

    peak ROE    lock
    8%          30%   -> stop at 2.4% when the peak is exactly 8%
    12%         43.75%
    16%         57.5%
    20%         71.25%
    24%         85%

The active tier is the highest one whose ``min_roe`` is at or below the
peak. The locked level is ``peak_roe * lock_fraction``. Because the fraction
is strictly below 1, the bar that makes a new high cannot also stop out.
The lock only ratchets up: a pullback updates neither the peak nor the tier.

The stop in phase 2 is the tighter of the hard stop and the lock, so a
mis-set tier cannot widen the loss. An exit reason, once set, is frozen.
The 7-day timeout is checked only when the price stop has not fired, so a
bar that is both stopped and expired reports the stop.

``mark`` does not drop the position. The caller closes it after reading
``exit``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum

from .clock import ensure_aware

# A price built as entry * (1 + stop) is not always the float <= that stop.
# 1e-9 ROE is far inside a tick, and treating it as a touch stops the
# position the operator asked to stop.
_TOUCH = 1e-9


class Side(Enum):
    LONG = "long"
    SHORT = "short"


class DslPhase(Enum):
    PHASE1 = "phase1"
    PHASE2 = "phase2"


class ExitReason(Enum):
    NONE = "none"
    HARD_STOP = "hard_stop"
    RATCHET = "ratchet"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class RatchetTier:
    min_roe: float
    lock_fraction: float


def default_tiers() -> tuple[RatchetTier, ...]:
    """Five tiers. Locks are linear from 30% to 85%, ROE steps of 4pp from the arm.

    This is the original Fastcast ladder. The crypto profile uses
    ``crypto_tiers`` instead. ``DslConfig()`` with no arguments still builds
    this ladder, so a caller that does not load ``configs/fastcast.toml``
    keeps the previous stops.
    """
    locks = (0.30, 0.4375, 0.575, 0.7125, 0.85)
    roes = (0.08, 0.12, 0.16, 0.20, 0.24)
    return tuple(RatchetTier(min_roe=roe, lock_fraction=lock) for roe, lock in zip(roes, locks, strict=True))


def crypto_tiers() -> tuple[RatchetTier, ...]:
    """Wider locks for a 1x crypto book.

    The 4 percentage-point ladder ratchets on an ordinary crypto day and the
    exit pays the taker fee. These triggers follow the local preset
    (8 / 15 / 30 / 50 / 100) with strictly increasing locks. That preset
    repeated a 30% lock on the second tier, which does not tighten the stop,
    so the second lock here is 45%.
    """
    rows = (
        (0.08, 0.30),
        (0.15, 0.45),
        (0.30, 0.60),
        (0.50, 0.75),
        (1.00, 0.85),
    )
    return tuple(RatchetTier(min_roe=roe, lock_fraction=lock) for roe, lock in rows)


@dataclass(frozen=True)
class DslConfig:
    hard_stop_roe: float = -0.15
    arm_roe: float = 0.08
    timeout_days: float = 7.0
    leverage: float = 1.0
    tiers: tuple[RatchetTier, ...] = field(default_factory=default_tiers)

    def __post_init__(self) -> None:
        validate_dsl(self)

    @property
    def timeout(self) -> timedelta:
        return timedelta(days=float(self.timeout_days))


@dataclass(frozen=True)
class DslState:
    symbol: str
    side: Side
    entry_price: float
    qty: float
    opened_at: datetime
    peak_roe: float = 0.0
    phase: DslPhase = DslPhase.PHASE1
    exit: ExitReason = ExitReason.NONE
    stop_roe: float = -0.15
    locked_roe: float = 0.0
    tier: int | None = None
    last_roe: float = 0.0

    @staticmethod
    def open(
        symbol: str,
        side: Side | str,
        entry_price: float,
        qty: float,
        opened_at: datetime,
        *,
        hard_stop_roe: float,
    ) -> DslState:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol is required")
        if isinstance(side, str):
            try:
                side = Side(side)
            except ValueError as exc:
                raise ValueError("side must be 'long' or 'short'") from exc
        if not isinstance(side, Side):
            raise ValueError("side must be 'long' or 'short'")
        if not _positive(entry_price):
            raise ValueError("entry_price must be finite and positive")
        if not _positive(qty):
            raise ValueError("qty must be finite and positive")
        opened_at = ensure_aware(opened_at)
        return DslState(
            symbol=symbol,
            side=side,
            entry_price=float(entry_price),
            qty=float(qty),
            opened_at=opened_at,
            stop_roe=float(hard_stop_roe),
        )


def validate_dsl(cfg: DslConfig) -> None:
    if not _finite(cfg.hard_stop_roe) or not cfg.hard_stop_roe < 0:
        raise ValueError("hard_stop_roe must be a negative finite number")
    if not _finite(cfg.arm_roe) or not cfg.arm_roe > 0:
        raise ValueError("arm_roe must be a positive finite number")
    if not _finite(cfg.timeout_days) or cfg.timeout_days <= 0:
        raise ValueError("timeout_days must be a positive finite number")
    if not _finite(cfg.leverage) or cfg.leverage <= 0:
        raise ValueError("leverage must be a positive finite number")
    if not cfg.tiers:
        raise ValueError("dsl tiers must not be empty")

    prev_roe = None
    prev_lock = None
    for i, tier in enumerate(cfg.tiers):
        if not _finite(tier.min_roe) or tier.min_roe <= 0:
            raise ValueError(f"dsl.tiers[{i}].min_roe must be positive")
        if not _finite(tier.lock_fraction) or not 0 < tier.lock_fraction < 1:
            raise ValueError(f"dsl.tiers[{i}].lock_fraction must be in (0, 1)")
        if prev_roe is not None and tier.min_roe <= prev_roe:
            raise ValueError("dsl tiers min_roe must be strictly increasing")
        if prev_lock is not None and tier.lock_fraction <= prev_lock:
            raise ValueError("dsl tiers lock_fraction must be strictly increasing")
        prev_roe = tier.min_roe
        prev_lock = tier.lock_fraction

    first = cfg.tiers[0].min_roe
    if abs(first - cfg.arm_roe) > 1e-9:
        raise ValueError("the first ratchet tier must arm at arm_roe")


def roe(entry_price: float, mark: float, side: Side, leverage: float) -> float:
    raw = (mark - entry_price) / entry_price
    if side is Side.SHORT:
        raw = -raw
    return raw * leverage


def step(state: DslState, mark: float, now: datetime, cfg: DslConfig) -> DslState:
    """Advance one position. An exit already stored on ``state`` is left as-is."""
    now = ensure_aware(now)
    if state.exit is not ExitReason.NONE:
        return state
    if not _positive(mark):
        raise ValueError("mark must be finite and positive")

    current = roe(state.entry_price, mark, state.side, cfg.leverage)
    peak = max(state.peak_roe, current)
    phase = DslPhase.PHASE2 if peak >= cfg.arm_roe else DslPhase.PHASE1
    tier_index, locked = _lock(peak, phase, cfg)
    if phase is DslPhase.PHASE1:
        stop = cfg.hard_stop_roe
    else:
        stop = max(cfg.hard_stop_roe, locked)

    exit_reason = ExitReason.NONE
    if current <= stop + _TOUCH:
        if phase is DslPhase.PHASE2 and locked >= cfg.hard_stop_roe:
            exit_reason = ExitReason.RATCHET
        else:
            exit_reason = ExitReason.HARD_STOP
    elif now - state.opened_at >= cfg.timeout:
        exit_reason = ExitReason.TIMEOUT

    return replace(
        state,
        peak_roe=peak,
        phase=phase,
        exit=exit_reason,
        stop_roe=stop,
        locked_roe=locked,
        tier=tier_index,
        last_roe=current,
    )


class DslBook:
    """One DSL state machine per open symbol."""

    def __init__(self, cfg: DslConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else DslConfig()
        self._positions: dict[str, DslState] = {}

    def open(
        self,
        symbol: str,
        side: Side | str,
        entry_price: float,
        qty: float,
        opened_at: datetime,
    ) -> DslState:
        if symbol in self._positions:
            raise ValueError(f"already open: {symbol}")
        state = DslState.open(
            symbol,
            side,
            entry_price,
            qty,
            opened_at,
            hard_stop_roe=self.cfg.hard_stop_roe,
        )
        self._positions[symbol] = state
        return state

    def mark(self, symbol: str, price: float, now: datetime) -> DslState:
        updated = step(self._positions[symbol], price, now, self.cfg)
        self._positions[symbol] = updated
        return updated

    def close(self, symbol: str) -> DslState:
        return self._positions.pop(symbol)

    def get(self, symbol: str) -> DslState:
        return self._positions[symbol]

    def symbols(self) -> tuple[str, ...]:
        return tuple(self._positions)


def _lock(peak: float, phase: DslPhase, cfg: DslConfig) -> tuple[int | None, float]:
    if phase is not DslPhase.PHASE2:
        return None, 0.0
    chosen: int | None = None
    for i, tier in enumerate(cfg.tiers):
        if peak + 1e-15 >= tier.min_roe:
            chosen = i
    if chosen is None:
        return None, 0.0
    return chosen, peak * cfg.tiers[chosen].lock_fraction


def _finite(value: float) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _positive(value: float) -> bool:
    return _finite(value) and float(value) > 0
