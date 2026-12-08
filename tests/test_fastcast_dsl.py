"""Two-phase DSL. Prices are built from the state's own lock so the boundary is exact."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from volcast.fastcast.dsl import (
    DslBook,
    DslConfig,
    DslPhase,
    DslState,
    ExitReason,
    RatchetTier,
    Side,
    roe,
    step,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
ENTRY = 100.0


def _book(**kwargs: float) -> DslBook:
    return DslBook(DslConfig(**kwargs))


def _long(book: DslBook | None = None) -> DslBook:
    book = book or _book()
    book.open("BTC", Side.LONG, ENTRY, 1.0, T0)
    return book


def test_default_ratchet_has_five_tiers_from_30_to_85_percent():
    cfg = DslConfig()
    assert len(cfg.tiers) == 5
    assert cfg.tiers[0].min_roe == pytest.approx(0.08)
    assert cfg.tiers[0].lock_fraction == pytest.approx(0.30)
    assert cfg.tiers[-1].min_roe == pytest.approx(0.24)
    assert cfg.tiers[-1].lock_fraction == pytest.approx(0.85)
    assert cfg.hard_stop_roe == pytest.approx(-0.15)
    assert cfg.timeout_days == pytest.approx(7)


def test_phase1_holds_above_the_hard_stop_and_exits_on_it():
    book = _long()
    held = book.mark("BTC", ENTRY * (1.0 - 0.15) + 0.01, T0)
    assert held.phase is DslPhase.PHASE1
    assert held.exit is ExitReason.NONE
    assert held.stop_roe == pytest.approx(-0.15)

    stopped = book.mark("BTC", ENTRY * (1.0 + held.stop_roe), T0)
    assert stopped.exit is ExitReason.HARD_STOP
    assert stopped.phase is DslPhase.PHASE1


def test_short_roe_is_positive_when_the_mark_falls():
    assert roe(ENTRY, 85.0, Side.SHORT, 1.0) == pytest.approx(0.15)
    book = DslBook()
    book.open("ETH", "short", ENTRY, 2.0, T0)
    stopped = book.mark("ETH", ENTRY * 1.15, T0)
    assert stopped.exit is ExitReason.HARD_STOP
    assert stopped.last_roe == pytest.approx(-0.15)


def test_ratchet_arms_at_8_percent_and_locks_30_percent_of_the_peak():
    book = _long()
    armed = book.mark("BTC", ENTRY * 1.08, T0)
    assert armed.phase is DslPhase.PHASE2
    assert armed.tier == 0
    assert armed.peak_roe == pytest.approx(0.08)
    assert armed.locked_roe == pytest.approx(0.08 * 0.30)
    assert armed.exit is ExitReason.NONE

    # A giveback that is still above the lock does not lower the peak or the stop.
    held = book.mark("BTC", ENTRY * (1.0 + armed.locked_roe) + 0.05, T0)
    assert held.exit is ExitReason.NONE
    assert held.phase is DslPhase.PHASE2
    assert held.peak_roe == pytest.approx(0.08)
    assert held.locked_roe == pytest.approx(armed.locked_roe)

    stopped = book.mark("BTC", ENTRY * (1.0 + held.locked_roe), T0)
    assert stopped.exit is ExitReason.RATCHET


def test_a_10_percent_peak_stays_on_the_first_tier():
    book = _long()
    state = book.mark("BTC", ENTRY * 1.10, T0)
    assert state.tier == 0
    assert state.locked_roe == pytest.approx(0.10 * 0.30)


def test_a_24_percent_peak_reaches_the_top_tier_and_the_lock_does_not_loosen():
    book = _long()
    top = book.mark("BTC", ENTRY * 1.24, T0)
    assert top.tier == 4
    assert top.locked_roe == pytest.approx(0.24 * 0.85)

    # 85% of a 24% peak sits at 20.4%, so 22% is still above the lock.
    mid = book.mark("BTC", ENTRY * 1.22, T0)
    assert mid.exit is ExitReason.NONE
    assert mid.tier == 4
    assert mid.peak_roe == pytest.approx(0.24)
    assert mid.locked_roe == pytest.approx(top.locked_roe)

    stopped = book.mark("BTC", ENTRY * (1.0 + mid.locked_roe), T0)
    assert stopped.exit is ExitReason.RATCHET


def test_between_tiers_uses_the_highest_tier_already_reached():
    book = _long()
    state = book.mark("BTC", ENTRY * 1.13, T0)
    assert state.tier == 1
    assert state.locked_roe == pytest.approx(0.13 * 0.4375)


def test_timeout_fires_at_7_days_and_loses_to_a_stop_on_the_same_bar():
    book = _long()
    almost = book.mark("BTC", ENTRY, T0 + timedelta(days=7) - timedelta(seconds=1))
    assert almost.exit is ExitReason.NONE
    expired = book.mark("BTC", ENTRY, T0 + timedelta(days=7))
    assert expired.exit is ExitReason.TIMEOUT

    fresh = _long()
    both = fresh.mark("BTC", ENTRY * (1.0 - 0.15), T0 + timedelta(days=8))
    assert both.exit is ExitReason.HARD_STOP


def test_an_exit_is_frozen():
    book = _long()
    stopped = book.mark("BTC", ENTRY * 0.80, T0)
    assert stopped.exit is ExitReason.HARD_STOP
    later = book.mark("BTC", ENTRY * 1.50, T0 + timedelta(hours=1))
    assert later.exit is ExitReason.HARD_STOP
    assert later.last_roe == pytest.approx(stopped.last_roe)
    assert later.phase is DslPhase.PHASE1


def test_leverage_scales_roe_so_a_4_percent_move_arms_at_2x():
    book = _book(leverage=2.0)
    book.open("BTC", Side.LONG, ENTRY, 1.0, T0)
    armed = book.mark("BTC", ENTRY * 1.04, T0)
    assert armed.last_roe == pytest.approx(0.08)
    assert armed.phase is DslPhase.PHASE2
    assert armed.tier == 0


def test_custom_tiers_are_honored():
    cfg = DslConfig(
        arm_roe=0.05,
        tiers=(
            RatchetTier(0.05, 0.25),
            RatchetTier(0.10, 0.50),
        ),
    )
    state = DslState.open("BTC", Side.LONG, ENTRY, 1.0, T0, hard_stop_roe=cfg.hard_stop_roe)
    stepped = step(state, ENTRY * 1.10, T0, cfg)
    assert stepped.tier == 1
    assert stepped.locked_roe == pytest.approx(0.10 * 0.50)


def test_bad_prices_and_a_second_open_are_rejected():
    book = _long()
    with pytest.raises(ValueError):
        book.open("BTC", Side.LONG, ENTRY, 1.0, T0)
    with pytest.raises(ValueError):
        DslState.open("BTC", Side.LONG, 0.0, 1.0, T0, hard_stop_roe=-0.15)
    with pytest.raises(ValueError):
        book.mark("BTC", 0.0, T0)
    with pytest.raises(ValueError):
        book.mark("BTC", ENTRY, datetime(2026, 1, 2))


def test_a_loosening_tier_is_rejected():
    with pytest.raises(ValueError):
        DslConfig(
            tiers=(
                RatchetTier(0.08, 0.50),
                RatchetTier(0.12, 0.40),
            )
        )
    with pytest.raises(ValueError):
        DslConfig(arm_roe=0.10)  # default first tier is still 0.08
    with pytest.raises(ValueError):
        DslConfig(tiers=(RatchetTier(0.08, 1.0),))
