"""Risk-gate transitions. Equity numbers are chosen so the 15% and 25% lines are exact."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from volcast.fastcast.risk import GateStatus, RiskGate, RiskGateError, RiskLimits

T0 = datetime(2026, 6, 1, 15, 0, tzinfo=timezone.utc)


def _gate(equity: float = 1000.0, **limits: float) -> RiskGate:
    return RiskGate(RiskLimits(**limits), equity, T0)


def test_daily_loss_halts_at_15_percent_and_stays_latched_until_the_next_utc_day():
    gate = _gate()
    tripped = gate.on_equity(850.0, T0)
    assert tripped.status is GateStatus.DAILY_HALT
    assert tripped.entries_allowed is False
    assert tripped.day_pnl == pytest.approx(-0.15)

    # A partial recovery the same day does not re-open entries.
    recovered = gate.on_equity(900.0, T0)
    assert recovered.status is GateStatus.DAILY_HALT

    rolled = gate.snapshot(T0 + timedelta(days=1))
    assert rolled.status is GateStatus.OPEN
    assert rolled.day_pnl == pytest.approx(0.0)
    assert rolled.day_start_equity == pytest.approx(900.0)


def test_just_inside_the_daily_limit_stays_open():
    snap = _gate().on_equity(850.01, T0)
    assert snap.status is GateStatus.OPEN
    assert snap.entries_allowed is True


def test_drawdown_halt_latches_until_reset_and_ignores_a_bounce():
    gate = _gate()
    gate.on_equity(2000.0, T0)
    tripped = gate.on_equity(1500.0, T0)
    assert tripped.status is GateStatus.DRAWDOWN_HALT
    assert tripped.drawdown == pytest.approx(0.25)
    assert tripped.peak_equity == pytest.approx(2000.0)

    bounce = gate.on_equity(1900.0, T0)
    assert bounce.status is GateStatus.DRAWDOWN_HALT
    assert bounce.peak_equity == pytest.approx(2000.0)

    cleared = gate.reset_drawdown(T0)
    assert cleared.status is GateStatus.OPEN
    assert cleared.peak_equity == pytest.approx(1900.0)
    assert cleared.drawdown == pytest.approx(0.0)


def test_drawdown_outranks_a_daily_halt_and_survives_the_day_roll():
    gate = _gate()
    both = gate.on_equity(700.0, T0)
    assert both.day_pnl == pytest.approx(-0.30)
    assert both.drawdown == pytest.approx(0.30)
    assert both.status is GateStatus.DRAWDOWN_HALT

    nxt = gate.snapshot(T0 + timedelta(days=1))
    assert nxt.status is GateStatus.DRAWDOWN_HALT
    assert nxt.day_pnl == pytest.approx(0.0)


def test_consecutive_losses_arm_a_cooldown_that_a_win_does_not_cancel():
    gate = _gate()
    gate.record_close(-1.0, T0)
    gate.record_close(-1.0, T0)
    scratch = gate.record_close(0.0, T0)
    assert scratch.status is GateStatus.OPEN
    assert scratch.consecutive_losses == 2

    cooled = gate.record_close(-1.0, T0)
    assert cooled.status is GateStatus.COOLDOWN
    assert cooled.entries_allowed is False
    assert cooled.cooldown_until == T0 + timedelta(minutes=60)

    # The win resets the streak so the next session does not re-trip immediately.
    won = gate.record_close(5.0, T0 + timedelta(minutes=1))
    assert won.consecutive_losses == 0
    assert won.status is GateStatus.COOLDOWN

    still = gate.snapshot(T0 + timedelta(minutes=59, seconds=59))
    assert still.status is GateStatus.COOLDOWN
    opened = gate.snapshot(T0 + timedelta(minutes=60))
    assert opened.status is GateStatus.OPEN
    assert opened.cooldown_until is None
    assert opened.consecutive_losses == 0


def test_drawdown_outranks_an_active_cooldown():
    gate = _gate()
    for _ in range(3):
        gate.record_close(-1.0, T0)
    assert gate.snapshot(T0).status is GateStatus.COOLDOWN
    crashed = gate.on_equity(700.0, T0)
    assert crashed.status is GateStatus.DRAWDOWN_HALT


def test_eighth_entry_is_the_last_and_the_cap_resets_next_utc_day():
    gate = _gate()
    for _ in range(7):
        snap = gate.record_entry(T0)
        assert snap.status is GateStatus.OPEN
    last = gate.record_entry(T0)
    assert last.entries_today == 8
    assert last.status is GateStatus.ENTRY_CAP

    with pytest.raises(RiskGateError) as caught:
        gate.record_entry(T0)
    assert caught.value.snapshot.entries_today == 8
    assert gate.snapshot(T0).entries_today == 8

    nxt = gate.record_entry(T0 + timedelta(days=1))
    assert nxt.entries_today == 1
    assert nxt.status is GateStatus.OPEN


def test_entry_cap_is_configurable():
    gate = _gate(max_entries_per_day=2)
    gate.record_entry(T0)
    snap = gate.record_entry(T0)
    assert snap.status is GateStatus.ENTRY_CAP
    with pytest.raises(RiskGateError):
        gate.record_entry(T0)


def test_halted_gate_refuses_an_entry_without_counting_it():
    gate = _gate()
    gate.on_equity(850.0, T0)
    with pytest.raises(RiskGateError):
        gate.record_entry(T0)
    assert gate.snapshot(T0).entries_today == 0


def test_naive_timestamp_and_bad_equity_are_rejected():
    with pytest.raises(ValueError):
        RiskGate(RiskLimits(), 1000.0, datetime(2026, 6, 1, 15, 0))
    gate = _gate()
    with pytest.raises(ValueError):
        gate.on_equity(0.0, T0)
    with pytest.raises(ValueError):
        gate.on_equity(float("nan"), T0)
    with pytest.raises(ValueError):
        gate.record_close(float("inf"), T0)


def test_limits_reject_a_halt_outside_the_unit_interval():
    with pytest.raises(ValueError):
        RiskLimits(daily_loss_halt=0.0)
    with pytest.raises(ValueError):
        RiskLimits(drawdown_halt=1.5)
    with pytest.raises(ValueError):
        RiskLimits(max_entries_per_day=0)
