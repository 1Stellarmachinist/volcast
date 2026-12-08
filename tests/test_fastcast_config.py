"""Fastcast config: the checked-in file matches the code defaults, and bad files fail closed."""

from __future__ import annotations

from pathlib import Path

import pytest

from volcast.config import load_config
from volcast.fastcast.config import FastcastConfig, FastcastConfigError, load_fastcast_config

ROOT = Path(__file__).resolve().parents[1]
FASTCAST = ROOT / "configs" / "fastcast.toml"

_ENV = (
    "VOLCAST_FASTCAST_DAILY_LOSS_HALT",
    "VOLCAST_FASTCAST_DRAWDOWN_HALT",
    "VOLCAST_FASTCAST_MAX_CONSECUTIVE_LOSSES",
    "VOLCAST_FASTCAST_COOLDOWN_MINUTES",
    "VOLCAST_FASTCAST_MAX_ENTRIES_PER_DAY",
    "VOLCAST_FASTCAST_HARD_STOP_ROE",
    "VOLCAST_FASTCAST_ARM_ROE",
    "VOLCAST_FASTCAST_TIMEOUT_DAYS",
    "VOLCAST_FASTCAST_LEVERAGE",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV:
        monkeypatch.delenv(key, raising=False)


def test_checked_in_file_matches_the_builtin_defaults(clean_env: None):
    loaded = load_fastcast_config(FASTCAST)
    builtin = FastcastConfig()
    assert loaded == builtin
    assert loaded.rebalance.interval_minutes == 15
    assert loaded.rebalance.signal_interval_bars == 24
    assert loaded.forecast.model_id == "amazon/chronos-3-mini"
    assert loaded.forecast.bar_minutes == 60
    assert loaded.forecast.horizon_bars == 24
    assert loaded.forecast.funding_as_target is False
    assert loaded.sizing.periods_per_year == 365 * 24
    assert loaded.risk.daily_loss_halt == pytest.approx(0.15)
    assert loaded.risk.drawdown_halt == pytest.approx(0.25)
    assert loaded.risk.max_entries_per_day == 8
    assert loaded.risk.max_consecutive_losses == 5
    assert len(loaded.dsl.tiers) == 5
    assert loaded.dsl.tiers[0].lock_fraction == pytest.approx(0.30)
    assert loaded.dsl.tiers[-1].min_roe == pytest.approx(1.0)
    assert loaded.dsl.tiers[-1].lock_fraction == pytest.approx(0.85)
    assert "KXBTCPERP" in loaded.venues.crypto
    assert loaded.venues.xyz == ()
    assert len(loaded.venues.crypto) == 19


def test_research_loader_rejects_the_fastcast_file():
    with pytest.raises(ValueError, match="Fastcast"):
        load_config(FASTCAST)


def test_unknown_key_is_an_error(tmp_path: Path):
    path = tmp_path / "bad.toml"
    path.write_text("[forecast]\nnope = 1\n", encoding="utf-8")
    with pytest.raises(FastcastConfigError, match="unknown config key"):
        load_fastcast_config(path)


def test_halt_outside_range_is_an_error(tmp_path: Path):
    path = tmp_path / "bad.toml"
    path.write_text("[risk]\ndaily_loss_halt = 1.5\n", encoding="utf-8")
    with pytest.raises(FastcastConfigError, match="daily_loss_halt"):
        load_fastcast_config(path)


def test_overlapping_venues_are_an_error(tmp_path: Path):
    path = tmp_path / "bad.toml"
    path.write_text('[venues]\ncrypto = ["BTC"]\nxyz = ["BTC"]\n', encoding="utf-8")
    with pytest.raises(FastcastConfigError, match="both venues"):
        load_fastcast_config(path)


def test_tiers_that_do_not_start_at_the_arm_are_an_error(tmp_path: Path):
    path = tmp_path / "bad.toml"
    path.write_text(
        "[dsl]\narm_roe = 0.08\n\n[[dsl.tiers]]\nmin_roe = 0.10\nlock_fraction = 0.30\n",
        encoding="utf-8",
    )
    with pytest.raises(FastcastConfigError, match="arm_roe"):
        load_fastcast_config(path)


def test_env_override_is_applied_and_revalidated(tmp_path: Path, clean_env: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOLCAST_FASTCAST_DAILY_LOSS_HALT", "0.10")
    monkeypatch.setenv("VOLCAST_FASTCAST_MAX_ENTRIES_PER_DAY", "4")
    cfg = load_fastcast_config(FASTCAST)
    assert cfg.risk.daily_loss_halt == pytest.approx(0.10)
    assert cfg.risk.max_entries_per_day == 4
    assert cfg.risk.drawdown_halt == pytest.approx(0.25)

    monkeypatch.setenv("VOLCAST_FASTCAST_ARM_ROE", "0.10")
    with pytest.raises(FastcastConfigError, match="arm_roe"):
        load_fastcast_config(FASTCAST)

    monkeypatch.delenv("VOLCAST_FASTCAST_ARM_ROE")
    monkeypatch.setenv("VOLCAST_FASTCAST_DAILY_LOSS_HALT", "nope")
    with pytest.raises(FastcastConfigError, match="not a number"):
        load_fastcast_config(FASTCAST)


def test_chronos2_checkpoint_is_rejected():
    with pytest.raises(FastcastConfigError, match="chronos-3"):
        from volcast.fastcast.config import ForecastConfig

        FastcastConfig(forecast=ForecastConfig(model_id="amazon/chronos-2"))
