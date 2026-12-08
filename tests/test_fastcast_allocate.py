"""Per-venue rank, vol target, filters, and the Chronos-3 frame contract.

These tests do not load Chronos. The pipeline is a fake that returns the
Chronos-3 `predict_df` shape.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
import pytest

from volcast.fastcast.config import FastcastConfig, ForecastConfig, VenuesConfig
from volcast.fastcast.cost import adverse_entry_ok, apply_funding_penalty, apply_inventory_skew
from volcast.fastcast.forecast import (
    ChronosUnavailable,
    SymbolBars,
    build_chronos_frames,
    forecast_closes,
)
from volcast.fastcast.ranking import rank_within_venues
from volcast.fastcast.risk import RiskGate, RiskLimits
from volcast.fastcast.sizing import size_within_venues
from volcast.fastcast.strategy import MarketState, filter_score, plan_targets
from volcast.fastcast.trend import apply_trend_gate, ema
from volcast.signals import rank_signal


def _cfg() -> FastcastConfig:
    return FastcastConfig(
        venues=VenuesConfig(
            crypto=("BTC", "ETH"),
            xyz=("xyz:AAPL", "xyz:MSFT"),
        )
    )


def _state(**overrides: pd.Series) -> MarketState:
    index = ["BTC", "ETH", "xyz:AAPL", "xyz:MSFT"]
    base = {
        "mu": pd.Series({"BTC": 0.02, "ETH": -0.01, "xyz:AAPL": 0.50, "xyz:MSFT": -0.40}),
        "sigma_h": pd.Series(0.02, index=index),
        "close": pd.Series({"BTC": 110.0, "ETH": 90.0, "xyz:AAPL": 110.0, "xyz:MSFT": 90.0}),
        "ema": pd.Series({"BTC": 100.0, "ETH": 100.0, "xyz:AAPL": 100.0, "xyz:MSFT": 100.0}),
        "mark": pd.Series(100.0, index=index),
        "signal_price": pd.Series(100.0, index=index),
        "funding_per_bar": pd.Series(0.0, index=index),
        "inventory": pd.Series(0.0, index=index),
        "current_weight": pd.Series(0.0, index=index),
    }
    base.update(overrides)
    return MarketState(**base)


def _open_gate():
    from datetime import datetime, timezone

    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    return RiskGate(RiskLimits(), 1000.0, now).snapshot(now)


def _bars(symbol: str, venue: str, *, funding: float | None, gap: bool = False) -> SymbolBars:
    minutes = _cfg().forecast.bar_minutes
    idx = pd.date_range("2026-06-01", periods=80, freq=pd.Timedelta(minutes=minutes), tz="UTC")
    if gap:
        idx = idx.delete(20)
    price = 100.0 * np.exp(np.linspace(0.0, 0.05, len(idx)))
    frame = pd.DataFrame(
        {
            "open": price,
            "high": price * 1.01,
            "low": price * 0.99,
            "close": price,
            "volume": np.full(len(idx), 10.0),
        },
        index=idx,
    )
    fund = None if funding is None else pd.Series(funding, index=idx)
    return SymbolBars(symbol, venue, frame, fund)


class _Pipe:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict_df(self, df, future_df=None, **kwargs):
        self.calls.append({"ids": sorted(df["id"].unique()), **kwargs})
        rows = []
        horizon = kwargs["prediction_length"]
        for symbol in df["id"].unique():
            times = future_df.loc[future_df["id"] == symbol, "timestamp"].iloc[:horizon]
            for ts in times:
                rows.append(
                    {
                        "id": symbol,
                        "timestamp": ts,
                        "target_name": "log_return_close",
                        "predictions": 0.01,
                        "0.1": 0.00,
                        "0.5": 0.01,
                        "0.9": 0.02,
                    }
                )
        return pd.DataFrame(rows)


def test_importing_fastcast_does_not_import_chronos_or_torch():
    assert "chronos" not in sys.modules
    assert "torch" not in sys.modules
    import volcast.fastcast.forecast  # noqa: F401

    assert "chronos" not in sys.modules
    assert "torch" not in sys.modules


def test_ranks_do_not_cross_venues():
    score = pd.Series({"BTC": 0.02, "ETH": -0.01, "xyz:AAPL": 0.50, "xyz:MSFT": -0.40})
    venue = pd.Series({"BTC": "crypto", "ETH": "crypto", "xyz:AAPL": "xyz", "xyz:MSFT": "xyz"})
    ranked = rank_within_venues(score, venue)
    crypto_only = rank_signal(score.loc[["BTC", "ETH"]])
    assert ranked["BTC"] == pytest.approx(crypto_only["BTC"])
    assert ranked["ETH"] == pytest.approx(crypto_only["ETH"])
    assert ranked["BTC"] > ranked["ETH"]
    # AAPL's much larger raw score does not pull BTC out of its own book.
    assert ranked["xyz:AAPL"] > ranked["xyz:MSFT"]


def test_sizing_is_dollar_neutral_inside_each_venue_and_flat_for_one_name():
    cfg = _cfg()
    ranks = pd.Series({"BTC": 1.0, "ETH": -1.0, "xyz:AAPL": 1.0, "xyz:MSFT": -1.0})
    sigma = pd.Series(0.02, index=ranks.index)
    venue = pd.Series({"BTC": "crypto", "ETH": "crypto", "xyz:AAPL": "xyz", "xyz:MSFT": "xyz"})
    sized = size_within_venues(ranks, sigma, venue, cfg)
    assert sized.loc[["BTC", "ETH"]].sum() == pytest.approx(0.0, abs=1e-10)
    assert sized.loc[["xyz:AAPL", "xyz:MSFT"]].sum() == pytest.approx(0.0, abs=1e-10)
    assert sized["BTC"] > 0
    assert sized["ETH"] < 0
    assert sized.abs().max() <= cfg.sizing.max_weight + 1e-9

    solo = size_within_venues(
        pd.Series({"BTC": 1.0}),
        pd.Series({"BTC": 0.02}),
        pd.Series({"BTC": "crypto"}),
        cfg,
    )
    assert solo["BTC"] == pytest.approx(0.0)


def test_funding_penalty_inventory_skew_and_trend_gate():
    mu = pd.Series({"BTC": 0.02, "ETH": -0.01})
    penalised = apply_funding_penalty(mu, pd.Series({"BTC": 0.001, "ETH": 0.001}), horizon_bars=4)
    assert penalised["BTC"] == pytest.approx(0.02 - 0.004)
    # Missing funding does not become a free zero when the penalty is on.
    missing = apply_funding_penalty(mu, pd.Series(dtype=float), horizon_bars=4)
    assert math.isnan(missing["BTC"])

    skewed = apply_inventory_skew(mu, pd.Series({"BTC": 0.20, "ETH": -0.20}), skew=0.5)
    assert skewed["BTC"] == pytest.approx(0.02 - 0.10)
    assert skewed["ETH"] == pytest.approx(-0.01 - 0.5 * -0.20)

    close = pd.Series({"BTC": 90.0, "ETH": 110.0})
    trend = pd.Series({"BTC": 100.0, "ETH": 100.0})
    gated = apply_trend_gate(mu, close, trend)
    assert gated["BTC"] == pytest.approx(0.0)  # long score under a falling trend
    assert gated["ETH"] == pytest.approx(0.0)  # short score against a rising trend

    prices = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert ema(prices, span=3).iloc[:2].isna().all()
    assert ema(prices, span=3).iloc[-1] > 0


def test_adverse_entry_refuses_a_chase():
    score = pd.Series({"BTC": 0.02, "ETH": -0.02})
    signal = pd.Series({"BTC": 100.0, "ETH": 100.0})
    chased = pd.Series({"BTC": 100.10, "ETH": 99.90})  # 10 bps, limit is 8
    ok = adverse_entry_ok(score, signal, chased, max_bps=8.0)
    assert not bool(ok["BTC"])
    assert not bool(ok["ETH"])
    calm = pd.Series({"BTC": 100.05, "ETH": 99.95})
    ok = adverse_entry_ok(score, signal, calm, max_bps=8.0)
    assert bool(ok["BTC"])
    assert bool(ok["ETH"])


def test_plan_flattens_on_a_halt_and_blocks_new_names_on_the_entry_cap():
    cfg = _cfg()
    state = _state()
    from datetime import datetime, timezone

    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    gate = RiskGate(RiskLimits(), 1000.0, now)
    halted = gate.on_equity(700.0, now)
    flat = plan_targets(state, cfg, halted)
    assert flat.flattened
    assert (flat.weights == 0.0).all()

    held = _state(current_weight=pd.Series({"BTC": 0.1, "ETH": -0.1, "xyz:AAPL": 0.0, "xyz:MSFT": 0.0}))
    capped_gate = RiskGate(RiskLimits(), 1000.0, now)
    for _ in range(8):
        cap = capped_gate.record_entry(now)
    plan = plan_targets(held, cfg, cap)
    assert plan.gate_status == "entry_cap"
    assert plan.weights["xyz:AAPL"] == pytest.approx(0.0)
    assert plan.weights["xyz:MSFT"] == pytest.approx(0.0)
    assert plan.weights["BTC"] > 0
    assert plan.weights["ETH"] < 0


def test_plan_longs_the_strongest_inside_each_venue():
    plan = plan_targets(_state(), _cfg(), _open_gate())
    assert plan.weights["BTC"] > 0
    assert plan.weights["ETH"] < 0
    assert plan.weights["xyz:AAPL"] > 0
    assert plan.weights["xyz:MSFT"] < 0
    assert plan.weights.loc[["BTC", "ETH"]].sum() == pytest.approx(0.0, abs=1e-10)
    assert plan.weights.loc[["xyz:AAPL", "xyz:MSFT"]].sum() == pytest.approx(0.0, abs=1e-10)
    assert "xyz:AAPL" not in plan.blocked


def test_missing_funding_drops_the_name_when_the_penalty_is_on():
    state = _state(funding_per_bar=pd.Series(dtype=float))
    score = filter_score(state, _cfg())
    assert (score == 0.0).all()


def test_chronos_frames_split_targets_from_calendar_and_omit_missing_funding():
    panel = _bars("BTC", "crypto", funding=None)
    frames = build_chronos_frames([panel], _cfg())
    assert frames.funding_observed is False
    assert "funding" not in frames.targets
    assert "log_return_close" in frames.targets
    assert set(frames.future.columns) >= {"id", "timestamp", "hour_sin", "dow_cos"}
    assert "log_return_close" not in frames.future.columns
    assert len(frames.future) == _cfg().forecast.horizon_bars
    assert frames.context["id"].nunique() == 1

    # A funding series is not a model target unless the config asks for it.
    funded = _bars("BTC", "crypto", funding=0.0001)
    skipped = build_chronos_frames([funded], _cfg())
    assert skipped.funding_observed is False
    assert "funding" not in skipped.targets

    from dataclasses import replace

    cfg = _cfg()
    asked = replace(cfg, forecast=replace(cfg.forecast, funding_as_target=True))
    both = build_chronos_frames([funded], asked)
    assert both.funding_observed is True
    assert "funding" in both.targets
    assert both.context["funding"].notna().all()


def test_a_gap_and_a_mixed_funding_panel_are_rejected():
    from dataclasses import replace

    with pytest.raises(ValueError, match="regular"):
        build_chronos_frames([_bars("BTC", "crypto", funding=None, gap=True)], _cfg())
    cfg = _cfg()
    asked = replace(cfg, forecast=replace(cfg.forecast, funding_as_target=True))
    with pytest.raises(ValueError, match="funding missing"):
        build_chronos_frames(
            [_bars("BTC", "crypto", funding=0.0001), _bars("ETH", "crypto", funding=None)],
            asked,
        )


def test_forecast_closes_calls_the_pipeline_once_per_venue_and_sums_the_close_path():
    pipe = _Pipe()
    panels = [
        _bars("BTC", "crypto", funding=0.0001),
        _bars("ETH", "crypto", funding=0.0001),
        _bars("xyz:AAPL", "xyz", funding=0.0001),
        _bars("xyz:MSFT", "xyz", funding=0.0001),
    ]
    out = forecast_closes(panels, _cfg(), pipe)
    assert len(pipe.calls) == 2
    assert all(call["cross_learning"] is False for call in pipe.calls)
    assert {call["target"][3] for call in pipe.calls} == {"log_return_close"}
    by_symbol = {row.symbol: row for row in out}
    horizon = _cfg().forecast.horizon_bars
    assert by_symbol["BTC"].mu == pytest.approx(0.01 * horizon)
    assert by_symbol["BTC"].close_hat == pytest.approx(by_symbol["BTC"].close * math.exp(0.01 * horizon))
    assert by_symbol["BTC"].engine == "chronos-3"
    assert by_symbol["BTC"].sigma_h > 0
    assert by_symbol["xyz:AAPL"].venue == "xyz"


def test_forecast_without_a_pipeline_names_the_chronos2_gap():
    with pytest.raises(ChronosUnavailable, match="Chronos-2"):
        forecast_closes([_bars("BTC", "crypto", funding=None)], _cfg(), pipeline=None)


def test_forecast_config_context_matches_the_research_default():
    assert ForecastConfig().context_len == 256
