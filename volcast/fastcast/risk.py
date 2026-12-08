"""Entry risk gate.

Four independent limits, one status, evaluated in a fixed order:

1. Drawdown halt — equity is 25% below its peak. Latched until
   ``reset_drawdown``. A bounce does not clear it, and the peak is not
   re-based while the latch is on.
2. Daily-loss halt — equity is 15% below where the UTC day started. Latched
   for the rest of that UTC day, including a partial recovery, and cleared
   when the date rolls.
3. Consecutive-loss cooldown — after ``max_consecutive_losses`` losing
   closes, new entries wait ``cooldown_minutes``. A later winning close
   resets the streak but does not end the cooldown early.
4. Entry cap — at most ``max_entries_per_day`` entries. Cleared on the UTC
   date roll.

Drawdown outranks a daily halt, which outranks a cooldown, which outranks
the entry cap. Only ``OPEN`` allows a new entry. The gate does not flatten
positions; the strategy reads ``entries_allowed`` and the DSL manages exits.

``drawdown`` on the snapshot is a non-negative fraction off the peak (0.25
means 25% down). ``volcast.evaluate.max_drawdown`` is signed the other way
(negative). Do not compare the two numbers directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

from .clock import ensure_aware


class GateStatus(Enum):
    OPEN = "open"
    DAILY_HALT = "daily_halt"
    DRAWDOWN_HALT = "drawdown_halt"
    COOLDOWN = "cooldown"
    ENTRY_CAP = "entry_cap"


class RiskGateError(RuntimeError):
    """An entry was refused. ``snapshot`` is the gate at the moment of refusal."""

    def __init__(self, snapshot: RiskSnapshot) -> None:
        self.snapshot = snapshot
        super().__init__(snapshot.reason)


@dataclass(frozen=True)
class RiskLimits:
    daily_loss_halt: float = 0.15
    drawdown_halt: float = 0.25
    max_consecutive_losses: int = 3
    cooldown_minutes: float = 60.0
    max_entries_per_day: int = 8

    def __post_init__(self) -> None:
        _check_fraction("daily_loss_halt", self.daily_loss_halt)
        _check_fraction("drawdown_halt", self.drawdown_halt)
        if isinstance(self.max_consecutive_losses, bool) or not isinstance(self.max_consecutive_losses, int):
            raise ValueError("max_consecutive_losses must be an int")
        if self.max_consecutive_losses < 1:
            raise ValueError("max_consecutive_losses must be >= 1")
        if isinstance(self.max_entries_per_day, bool) or not isinstance(self.max_entries_per_day, int):
            raise ValueError("max_entries_per_day must be an int")
        if self.max_entries_per_day < 1:
            raise ValueError("max_entries_per_day must be >= 1")
        if not _finite(self.cooldown_minutes) or self.cooldown_minutes <= 0:
            raise ValueError("cooldown_minutes must be a positive finite number")


@dataclass(frozen=True)
class RiskSnapshot:
    status: GateStatus
    entries_allowed: bool
    reason: str
    equity: float
    peak_equity: float
    day_start_equity: float
    day_pnl: float
    drawdown: float
    consecutive_losses: int
    entries_today: int
    cooldown_until: datetime | None
    as_of: datetime


class RiskGate:
    """Stateful entry gate. All timestamps must be timezone-aware."""

    def __init__(self, limits: RiskLimits, equity: float, now: datetime) -> None:
        if not _finite(equity) or equity <= 0:
            raise ValueError("equity must be finite and positive")
        now = ensure_aware(now)
        self.limits = limits
        self._equity = float(equity)
        self._peak = float(equity)
        self._day_start = float(equity)
        self._day = now.date()
        self._entries = 0
        self._consec = 0
        self._daily_halted = False
        self._drawdown_latched = False
        self._cooldown_until: datetime | None = None

    def on_equity(self, equity: float, now: datetime) -> RiskSnapshot:
        """Mark the account. May latch the daily-loss or drawdown halt."""
        if not _finite(equity) or equity <= 0:
            raise ValueError("equity must be finite and positive")
        now = ensure_aware(now)
        self._equity = float(equity)
        self._roll(now)
        if not self._drawdown_latched:
            self._peak = max(self._peak, self._equity)
        self._refresh_halts()
        return self.snapshot(now)

    def record_entry(self, now: datetime) -> RiskSnapshot:
        """Count one new entry. Raises ``RiskGateError`` when entries are blocked.

        The entry that reaches the cap is accepted; the next one is refused.
        """
        now = ensure_aware(now)
        self._roll(now)
        current = self.snapshot(now)
        if not current.entries_allowed:
            raise RiskGateError(current)
        self._entries += 1
        return self.snapshot(now)

    def record_close(self, pnl: float, now: datetime) -> RiskSnapshot:
        """Update the consecutive-loss streak from a realized close.

        ``pnl < 0`` is a loss, ``pnl > 0`` resets the streak, ``pnl == 0`` is
        a scratch and changes nothing. Arming the cooldown does not cancel it
        if a later close wins.
        """
        if not _finite(pnl):
            raise ValueError("pnl must be finite")
        now = ensure_aware(now)
        self._roll(now)
        if pnl < 0:
            self._consec += 1
            if self._consec >= self.limits.max_consecutive_losses:
                self._cooldown_until = now + timedelta(minutes=self.limits.cooldown_minutes)
        elif pnl > 0:
            self._consec = 0
        return self.snapshot(now)

    def reset_drawdown(self, now: datetime) -> RiskSnapshot:
        """Operator acknowledgement. Re-bases the peak to current equity.

        This is the only way out of a drawdown halt. It does not clear a
        daily halt, a cooldown, or the entry cap.
        """
        now = ensure_aware(now)
        self._roll(now)
        self._peak = self._equity
        self._drawdown_latched = False
        self._refresh_halts()
        return self.snapshot(now)

    def snapshot(self, now: datetime) -> RiskSnapshot:
        """Re-evaluate time-based transitions without a new equity print."""
        now = ensure_aware(now)
        self._roll(now)
        if self._cooldown_until is not None and now >= self._cooldown_until:
            self._cooldown_until = None
        return self._view(now)

    def _roll(self, now: datetime) -> None:
        day = now.date()
        if day == self._day:
            return
        self._day = day
        self._day_start = self._equity
        self._entries = 0
        self._daily_halted = False

    def _refresh_halts(self) -> None:
        if self._drawdown() >= self.limits.drawdown_halt:
            self._drawdown_latched = True
        if self._day_pnl() <= -self.limits.daily_loss_halt:
            self._daily_halted = True

    def _drawdown(self) -> float:
        if self._peak <= 0:
            return 0.0
        return max(0.0, (self._peak - self._equity) / self._peak)

    def _day_pnl(self) -> float:
        if self._day_start <= 0:
            return 0.0
        return (self._equity - self._day_start) / self._day_start

    def _view(self, now: datetime) -> RiskSnapshot:
        dd = self._drawdown()
        day_pnl = self._day_pnl()
        limits = self.limits
        cooldown_active = self._cooldown_until is not None and now < self._cooldown_until

        if self._drawdown_latched:
            status = GateStatus.DRAWDOWN_HALT
            reason = f"drawdown {dd:.2%} >= {limits.drawdown_halt:.2%}"
        elif self._daily_halted:
            status = GateStatus.DAILY_HALT
            reason = f"daily loss {day_pnl:.2%} <= -{limits.daily_loss_halt:.2%}"
        elif cooldown_active:
            status = GateStatus.COOLDOWN
            until = self._cooldown_until.isoformat() if self._cooldown_until else ""
            reason = f"consecutive losses {self._consec}; cooldown until {until}"
        elif self._entries >= limits.max_entries_per_day:
            status = GateStatus.ENTRY_CAP
            reason = f"entry cap {self._entries}/{limits.max_entries_per_day}"
        else:
            status = GateStatus.OPEN
            reason = "entries allowed"

        return RiskSnapshot(
            status=status,
            entries_allowed=status is GateStatus.OPEN,
            reason=reason,
            equity=self._equity,
            peak_equity=self._peak,
            day_start_equity=self._day_start,
            day_pnl=day_pnl,
            drawdown=dd,
            consecutive_losses=self._consec,
            entries_today=self._entries,
            cooldown_until=self._cooldown_until,
            as_of=now,
        )


def _finite(value: float) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _check_fraction(name: str, value: float) -> None:
    if not _finite(value) or not 0 < float(value) <= 1:
        raise ValueError(f"{name} must be in (0, 1]")
