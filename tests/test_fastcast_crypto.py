"""Crypto profile: annualization, health, correlation, ensemble, costs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from volcast.fastcast.annualize import annualized_vol, crypto_periods_per_year
from volcast.fastcast.config import FastcastConfig, FastcastConfigError, SizingConfig, VenuesConfig
from volcast.fastcast.correlation import apply_correlation_cap, restore_dollar_neutrality
from volcast.fastcast.cost import funding_per_bar_from_window
from volcast.fastcast.dsl import DslConfig, crypto_tiers, default_tiers
from volcast.fastcast.ensemble import build_signal, lookback_expected_return
from volcast.fastcast.health import ForecastHealth
from volcast.fastcast.research import delayed_net_returns
from volcast.fastcast.risk import RiskGate, RiskLimits
from volcast.fastcast.strategy import MarketState, plan_targets


def test_four_hour_bars_are_not_annualized_as_days():
    assert crypto_periods_per_year(15) == 365 * 24 * 4
    assert crypto_periods_per_year(60) == 365 * 24
    assert crypto_periods_per_year(240) == 365 * 6
    assert crypto_periods_per_year(1440) == 365
    hourly = annualized_vol(0.01, horizon_bars=1, bar_minutes=60)
    assert hourly == pytest.approx(0.01 * math.sqrt(365 * 24))
    # The local export used periods=365 on 4-hour bars. That is sqrt(6) too small.
    wrong = 0.01 * math.sqrt(365)
    right = annualized_vol(0.01, horizon_bars=1, bar_minutes=240)
    assert right / wrong == pytest.approx(math.sqrt(6))


def test_a_periods_count_that_does_not_match_the_bar_is_rejected():
    cfg = FastcastConfig()
    bad = SizingConfig(
        target_vol=cfg.sizing.target_vol,
        max_weight=cfg.sizing.max_weight,
        max_gross=cfg.sizing.max_gross,
        max_correlation=cfg.sizing.max_correlation,
        min_volume_usd=cfg.sizing.min_volume_usd,
        max_turnover=cfg.sizing.max_turnover,
        periods_per_year=365,
    )
    with pytest.raises(FastcastConfigError, match="sqrt\\(6\\)|periods_per_year"):
        FastcastConfig(sizing=bad)


def test_dsl_config_keeps_the_original_ladder_and_the_profile_uses_the_wider_one():
    original = DslConfig()
    assert original.tiers[-1].min_roe == pytest.approx(0.24)
    wider = crypto_tiers()
    assert wider[1].min_roe == pytest.approx(0.15)
    assert wider[1].lock_fraction == pytest.approx(0.45)
    assert wider[-1].min_roe == pytest.approx(1.0)
    assert default_tiers()[-1].min_roe == pytest.approx(0.24)
    assert FastcastConfig().dsl.tiers[-1].min_roe == pytest.approx(1.0)


def test_health_stays_off_until_the_leg_has_been_scored_and_paid():
    health = ForecastHealth(window=4, min_observations=4, min_hit_rate=0.5, blowout_multiple=3)
    assert health.weight("momentum") == 0.0
    for _ in range(3):
        health.record("momentum", predicted=0.01, realized=0.02)
    assert health.weight("momentum") == 0.0
    health.record("momentum", predicted=0.01, realized=0.02)
    assert health.weight("momentum") == 1.0
    cold = ForecastHealth(window=4, min_observations=4, min_hit_rate=0.5, blowout_multiple=3)
    for _ in range(4):
        cold.record("reversal", predicted=0.02, realized=-0.01)
    assert cold.weight("reversal") == 0.0
    assert "hit rate" in cold.status("reversal").reason or "signed" in cold.status("reversal").reason


def test_a_blowout_turns_the_leg_off():
    health = ForecastHealth(window=4, min_observations=4, min_hit_rate=0.5, blowout_multiple=3)
    health.record("chronos", predicted=0.01, realized=0.01)
    health.record("chronos", predicted=0.01, realized=0.02)
    health.record("chronos", predicted=0.01, realized=-0.01)
    health.record("chronos", predicted=5.0, realized=0.0)
    assert health.weight("chronos") == 0.0
    assert health.status("chronos").reason == "forecast error blowout"


def test_correlation_cap_drops_the_weaker_same_sign_name_and_keeps_the_hedge():
    weights = pd.Series({"BTC": 0.4, "ETH": 0.3, "SOL": -0.5})
    corr = pd.DataFrame(
        [
            [1.0, 0.95, 0.90],
            [0.95, 1.0, 0.80],
            [0.90, 0.80, 1.0],
        ],
        index=["BTC", "ETH", "SOL"],
        columns=["BTC", "ETH", "SOL"],
    )
    capped = apply_correlation_cap(weights, corr, max_corr=0.85)
    assert capped["BTC"] == pytest.approx(0.4)
    assert capped["ETH"] == pytest.approx(0.0)
    assert capped["SOL"] == pytest.approx(-0.5)
    neutral = restore_dollar_neutrality(capped)
    assert neutral["ETH"] == pytest.approx(0.0)
    assert neutral.sum() == pytest.approx(0.0, abs=1e-12)
    assert neutral["BTC"] > 0
    assert neutral["SOL"] < 0


def test_build_signal_is_flat_until_a_leg_is_healthy_and_scales_the_lookback():
    idx = pd.date_range("2026-06-01", periods=200, freq="h", tz="UTC")
    btc = pd.Series(np.linspace(100, 170, len(idx)), index=idx)
    eth = pd.Series(np.linspace(100, 80, len(idx)), index=idx)
    closes = pd.DataFrame({"KXBTCPERP": btc, "KXETHPERP": eth})
    cfg = FastcastConfig()
    cold = ForecastHealth(window=4, min_observations=4)
    flat = build_signal(closes, cfg, cold)
    assert (flat == 0.0).all()

    # 168-bar log move, scaled to a 24-bar hold, is the move divided by 7.
    expected = lookback_expected_return(closes, 168, 24, sign=1.0)
    assert expected["KXBTCPERP"] == pytest.approx(math.log(170 / btc.iloc[-169]) / 7)
    assert expected["KXETHPERP"] < 0

    warm = ForecastHealth(window=4, min_observations=4, min_hit_rate=0.5, blowout_multiple=3)
    for _ in range(4):
        warm.record("momentum", 0.01, 0.02)
    live = build_signal(closes, cfg, warm)
    assert live["KXBTCPERP"] == pytest.approx(expected["KXBTCPERP"])
    assert live["KXETHPERP"] == pytest.approx(expected["KXETHPERP"])


def test_funding_window_is_pro_rated_and_the_deadband_is_zero():
    # 2% cap over 8 hours is 0.25% per hour, and 24 hours of it is three windows.
    per_hour = funding_per_bar_from_window(0.02, bar_minutes=60)
    assert per_hour == pytest.approx(0.02 / 8)
    assert per_hour * 24 == pytest.approx(0.06)
    assert funding_per_bar_from_window(0.00005, bar_minutes=60) == 0.0
    # Copying the 8-hour rate onto every hour would be 8x too large.
    assert 0.02 / per_hour == pytest.approx(8)


def test_delayed_book_pays_the_fee_on_the_way_in_and_out():
    idx = pd.RangeIndex(4)
    weights = pd.DataFrame({"BTC": [1.0, 1.0, 0.0, 0.0]}, index=idx)
    returns = pd.DataFrame({"BTC": [0.0, 0.10, -0.05, 0.0]}, index=idx)
    net = delayed_net_returns(weights, returns, fee_rate=0.01)
    # Enter at 0 (pay 1%), earn +10% on bar 1, exit at 2 (pay 1%), earn 0 after.
    # Bar 2's return is earned by the weight from bar 1, which is still 1, so -5% too.
    assert net.iloc[0] == pytest.approx(-0.01)
    assert net.iloc[1] == pytest.approx(0.10)
    assert net.iloc[2] == pytest.approx(-0.05 - 0.01)
    assert net.sum() == pytest.approx(0.10 - 0.05 - 0.02)


def test_volume_floor_and_correlation_input_do_not_change_a_call_that_omits_them():
    from datetime import datetime, timezone

    index = ["KXBTCPERP", "KXETHPERP"]
    state = MarketState(
        mu=pd.Series({"KXBTCPERP": 0.02, "KXETHPERP": -0.02}),
        sigma_h=pd.Series(0.02, index=index),
        close=pd.Series({"KXBTCPERP": 110.0, "KXETHPERP": 90.0}),
        ema=pd.Series({"KXBTCPERP": 100.0, "KXETHPERP": 100.0}),
        mark=pd.Series(100.0, index=index),
        signal_price=pd.Series(100.0, index=index),
        funding_per_bar=pd.Series(0.0, index=index),
        inventory=pd.Series(0.0, index=index),
        current_weight=pd.Series(0.0, index=index),
    )
    cfg = FastcastConfig(venues=VenuesConfig(crypto=("KXBTCPERP", "KXETHPERP"), xyz=()))
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    gate = RiskGate(RiskLimits(max_consecutive_losses=5), 1000.0, now).snapshot(now)
    plan = plan_targets(state, cfg, gate)
    assert plan.weights["KXBTCPERP"] > 0
    assert plan.weights["KXETHPERP"] < 0
    assert plan.weights.sum() == pytest.approx(0.0, abs=1e-8)
    thin = plan_targets(state, cfg, gate, volume_usd=pd.Series({"KXBTCPERP": 100.0, "KXETHPERP": 100.0}))
    assert (thin.weights == 0.0).all()
