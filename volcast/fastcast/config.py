"""Strict TOML schema for Fastcast.

The research loader in ``volcast.config`` drops unknown keys and keeps going.
This one does the opposite: a key it does not know, a fraction out of range,
or a ratchet tier that would loosen the stop is an error. The defaults match
``configs/fastcast.toml``.

Environment overrides, applied after the file and validated again:

    VOLCAST_FASTCAST_DAILY_LOSS_HALT
    VOLCAST_FASTCAST_DRAWDOWN_HALT
    VOLCAST_FASTCAST_MAX_CONSECUTIVE_LOSSES
    VOLCAST_FASTCAST_COOLDOWN_MINUTES
    VOLCAST_FASTCAST_MAX_ENTRIES_PER_DAY
    VOLCAST_FASTCAST_HARD_STOP_ROE
    VOLCAST_FASTCAST_ARM_ROE
    VOLCAST_FASTCAST_TIMEOUT_DAYS
    VOLCAST_FASTCAST_LEVERAGE

Changing ``ARM_ROE`` without a tier that starts at the new arm fails closed.
``RiskLimits()`` with no arguments still uses 3 consecutive losses. The
loaded crypto profile uses 5, because one correlated dump can close several
names in the same hour and 3 would cool the book off a single afternoon.
The cooldown length is 60 minutes in both.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import tomllib

from .annualize import crypto_periods_per_year
from .dsl import DslConfig, RatchetTier, crypto_tiers
from .risk import RiskLimits
from .universe import KALSHI_CRYPTO_PERPS

_TOP = ("forecast", "rebalance", "venues", "ensemble", "cost", "trend", "sizing", "risk", "dsl")
_FORECAST = (
    "model_id",
    "context_len",
    "horizon_bars",
    "bar_minutes",
    "vol_window",
    "quantile_levels",
    "cross_learning",
    "funding_as_target",
)
_REBALANCE = ("interval_minutes", "signal_interval_bars")
_VENUES = ("crypto", "xyz")
_ENSEMBLE = (
    "momentum_lookback_bars",
    "reversal_lookback_bars",
    "health_window",
    "health_min_observations",
    "health_min_hit_rate",
    "health_blowout_multiple",
)
_COST = (
    "funding_penalty",
    "adverse_entry_bps",
    "inventory_skew",
    "taker_fee_rate",
    "maker_fee_rate",
    "min_edge_rate",
    "funding_cap",
    "funding_deadband",
    "funding_window_hours",
)
_TREND = ("ema_span",)
_SIZING = (
    "target_vol",
    "max_weight",
    "max_gross",
    "max_correlation",
    "min_volume_usd",
    "max_turnover",
    "periods_per_year",
)
_RISK = (
    "daily_loss_halt",
    "drawdown_halt",
    "max_consecutive_losses",
    "cooldown_minutes",
    "max_entries_per_day",
)
_DSL = ("hard_stop_roe", "arm_roe", "timeout_days", "leverage", "tiers")
_TIER = ("min_roe", "lock_fraction")

# Hourly bars, 24/7. 365 * 24. The equity research sizer assumes 252 sessions.
# Fastcast refuses a periods_per_year that does not match forecast.bar_minutes.
_BAR_MINUTES = 60
_PERIODS = crypto_periods_per_year(_BAR_MINUTES)

DEFAULT_CRYPTO = KALSHI_CRYPTO_PERPS
DEFAULT_XYZ: tuple[str, ...] = ()


class FastcastConfigError(ValueError):
    """The Fastcast TOML (or an env override of it) failed validation."""


@dataclass(frozen=True)
class ForecastConfig:
    # chronos-3-base is 473M and the model card says it needs a GPU.
    # chronos-3-mini is 46M, the card's CPU-with-few-cores model, and the
    # one a Celeron can finish inside the 15-minute risk loop. Tiny is the
    # fallback if mini misses the budget; the caller enforces the budget.
    model_id: str = "amazon/chronos-3-mini"
    context_len: int = 256
    horizon_bars: int = 24
    bar_minutes: int = _BAR_MINUTES
    vol_window: int = 20
    quantile_levels: tuple[float, ...] = (0.1, 0.5, 0.9)
    cross_learning: bool = False
    # A repeated funding rate is not a covariate. Real per-window funding
    # is a cost. Set this true only when every bar carries that bar's own rate.
    funding_as_target: bool = False


@dataclass(frozen=True)
class RebalanceConfig:
    # Risk, stops, and the adverse-entry check run on this clock.
    # The alpha itself refreshes every signal_interval_bars forecast bars.
    interval_minutes: int = 15
    signal_interval_bars: int = 24


@dataclass(frozen=True)
class VenuesConfig:
    crypto: tuple[str, ...] = DEFAULT_CRYPTO
    xyz: tuple[str, ...] = DEFAULT_XYZ


@dataclass(frozen=True)
class EnsembleConfig:
    momentum_lookback_bars: int = 168
    reversal_lookback_bars: int = 72
    health_window: int = 14
    health_min_observations: int = 14
    health_min_hit_rate: float = 0.50
    health_blowout_multiple: float = 3.0


@dataclass(frozen=True)
class CostConfig:
    funding_penalty: bool = True
    adverse_entry_bps: float = 8.0
    inventory_skew: float = 0.5
    # Entry-tier Kalshi perp fees, as a fraction of notional. The hurdle
    # uses the taker round trip so a maker fill is a bonus, not an assumption.
    taker_fee_rate: float = 0.0012
    maker_fee_rate: float = 0.0002
    min_edge_rate: float = 0.0024
    funding_cap: float = 0.02
    funding_deadband: float = 0.0001
    funding_window_hours: float = 8.0


@dataclass(frozen=True)
class TrendConfig:
    ema_span: int = 48


@dataclass(frozen=True)
class SizingConfig:
    target_vol: float = 0.15
    max_weight: float = 0.15
    max_gross: float = 0.80
    max_correlation: float = 0.85
    min_volume_usd: float = 2_000_000.0
    max_turnover: float = 0.40
    periods_per_year: int = _PERIODS


def _default_risk() -> RiskLimits:
    # The state-machine default stays at 3. The crypto profile uses 5.
    return RiskLimits(max_consecutive_losses=5)


def _default_dsl() -> DslConfig:
    # DslConfig() with no arguments keeps the original 4pp ladder.
    return DslConfig(tiers=crypto_tiers())


@dataclass(frozen=True)
class FastcastConfig:
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    rebalance: RebalanceConfig = field(default_factory=RebalanceConfig)
    venues: VenuesConfig = field(default_factory=VenuesConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    trend: TrendConfig = field(default_factory=TrendConfig)
    sizing: SizingConfig = field(default_factory=SizingConfig)
    risk: RiskLimits = field(default_factory=_default_risk)
    dsl: DslConfig = field(default_factory=_default_dsl)

    def __post_init__(self) -> None:
        validate_fastcast(self)

    def venue_of(self, symbol: str) -> str:
        if symbol in self.venues.crypto:
            return "crypto"
        if symbol in self.venues.xyz:
            return "xyz"
        raise FastcastConfigError(f"symbol is not in a configured venue: {symbol}")

    def symbols(self) -> tuple[str, ...]:
        return self.venues.crypto + self.venues.xyz


def validate_fastcast(cfg: FastcastConfig) -> None:
    fc = cfg.forecast
    if not isinstance(fc.model_id, str) or not fc.model_id.startswith("amazon/chronos-3"):
        raise FastcastConfigError("forecast.model_id must be an amazon/chronos-3 checkpoint")
    _pos_int("forecast.context_len", fc.context_len, minimum=8)
    if fc.context_len > 32768:
        raise FastcastConfigError("forecast.context_len exceeds the Chronos-3 limit of 32768")
    _pos_int("forecast.horizon_bars", fc.horizon_bars)
    _pos_int("forecast.bar_minutes", fc.bar_minutes)
    _pos_int("forecast.vol_window", fc.vol_window, minimum=3)
    if not isinstance(fc.cross_learning, bool):
        raise FastcastConfigError("forecast.cross_learning must be a bool")
    _quantiles(fc.quantile_levels)

    _pos_int("rebalance.interval_minutes", cfg.rebalance.interval_minutes)
    _pos_int("rebalance.signal_interval_bars", cfg.rebalance.signal_interval_bars)
    bar = fc.bar_minutes
    step = cfg.rebalance.interval_minutes
    if bar % step != 0 and step % bar != 0:
        raise FastcastConfigError("rebalance.interval_minutes and forecast.bar_minutes must nest")

    _symbols("venues.crypto", cfg.venues.crypto)
    _symbols("venues.xyz", cfg.venues.xyz, allow_empty=True)
    overlap = set(cfg.venues.crypto) & set(cfg.venues.xyz)
    if overlap:
        raise FastcastConfigError(f"symbol listed in both venues: {sorted(overlap)[0]}")

    if not isinstance(fc.funding_as_target, bool):
        raise FastcastConfigError("forecast.funding_as_target must be a bool")

    ens = cfg.ensemble
    _pos_int("ensemble.momentum_lookback_bars", ens.momentum_lookback_bars, minimum=2)
    _pos_int("ensemble.reversal_lookback_bars", ens.reversal_lookback_bars, minimum=2)
    _pos_int("ensemble.health_window", ens.health_window, minimum=2)
    _pos_int("ensemble.health_min_observations", ens.health_min_observations, minimum=1)
    if ens.health_min_observations > ens.health_window:
        raise FastcastConfigError("ensemble.health_min_observations cannot exceed health_window")
    if not _finite(ens.health_min_hit_rate) or not 0 < ens.health_min_hit_rate <= 1:
        raise FastcastConfigError("ensemble.health_min_hit_rate must be in (0, 1]")
    if not _finite(ens.health_blowout_multiple) or ens.health_blowout_multiple <= 0:
        raise FastcastConfigError("ensemble.health_blowout_multiple must be positive")

    if not isinstance(cfg.cost.funding_penalty, bool):
        raise FastcastConfigError("cost.funding_penalty must be a bool")
    if not _finite(cfg.cost.adverse_entry_bps) or cfg.cost.adverse_entry_bps < 0:
        raise FastcastConfigError("cost.adverse_entry_bps must be >= 0")
    if not _finite(cfg.cost.inventory_skew) or cfg.cost.inventory_skew < 0:
        raise FastcastConfigError("cost.inventory_skew must be >= 0")
    for name in ("taker_fee_rate", "maker_fee_rate", "min_edge_rate", "funding_deadband"):
        value = getattr(cfg.cost, name)
        if not _finite(value) or value < 0:
            raise FastcastConfigError(f"cost.{name} must be >= 0")
    if not _finite(cfg.cost.funding_cap) or cfg.cost.funding_cap <= 0:
        raise FastcastConfigError("cost.funding_cap must be positive")
    if not _finite(cfg.cost.funding_window_hours) or cfg.cost.funding_window_hours <= 0:
        raise FastcastConfigError("cost.funding_window_hours must be positive")

    _pos_int("trend.ema_span", cfg.trend.ema_span, minimum=2)

    if not _finite(cfg.sizing.target_vol) or cfg.sizing.target_vol <= 0:
        raise FastcastConfigError("sizing.target_vol must be positive")
    if not _finite(cfg.sizing.max_weight) or not 0 < cfg.sizing.max_weight <= 1:
        raise FastcastConfigError("sizing.max_weight must be in (0, 1]")
    if not _finite(cfg.sizing.max_gross) or not 0 < cfg.sizing.max_gross:
        raise FastcastConfigError("sizing.max_gross must be positive")
    if not _finite(cfg.sizing.max_correlation) or not 0 < cfg.sizing.max_correlation <= 1:
        raise FastcastConfigError("sizing.max_correlation must be in (0, 1]")
    if not _finite(cfg.sizing.min_volume_usd) or cfg.sizing.min_volume_usd < 0:
        raise FastcastConfigError("sizing.min_volume_usd must be >= 0")
    if not _finite(cfg.sizing.max_turnover) or cfg.sizing.max_turnover <= 0:
        raise FastcastConfigError("sizing.max_turnover must be positive")
    _pos_int("sizing.periods_per_year", cfg.sizing.periods_per_year)
    expected = crypto_periods_per_year(fc.bar_minutes)
    if cfg.sizing.periods_per_year != expected:
        raise FastcastConfigError(
            f"sizing.periods_per_year must be {expected} for {fc.bar_minutes}-minute bars "
            "in a 365-day 24/7 year. A bare 365 on 4-hour bars understates vol by sqrt(6)."
        )

    # RiskLimits and DslConfig validate themselves. Re-run so a hand-built
    # nested object that skipped its own constructor still fails here.
    RiskLimits(
        daily_loss_halt=cfg.risk.daily_loss_halt,
        drawdown_halt=cfg.risk.drawdown_halt,
        max_consecutive_losses=cfg.risk.max_consecutive_losses,
        cooldown_minutes=cfg.risk.cooldown_minutes,
        max_entries_per_day=cfg.risk.max_entries_per_day,
    )
    DslConfig(
        hard_stop_roe=cfg.dsl.hard_stop_roe,
        arm_roe=cfg.dsl.arm_roe,
        timeout_days=cfg.dsl.timeout_days,
        leverage=cfg.dsl.leverage,
        tiers=cfg.dsl.tiers,
    )


def load_fastcast_config(path: str | os.PathLike[str] | None = None) -> FastcastConfig:
    """Load and validate a Fastcast TOML file, then apply ``VOLCAST_FASTCAST_*``."""
    cfg = FastcastConfig()
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"config file not found: {p}")
        with p.open("rb") as fh:
            raw = tomllib.load(fh)
        cfg = _from_toml(raw)
    return _apply_env(cfg)


def _from_toml(raw: dict[str, Any]) -> FastcastConfig:
    if not isinstance(raw, dict):
        raise FastcastConfigError("config root must be a table")
    _unknown(raw, _TOP, "")
    forecast = _table(raw, "forecast", _FORECAST)
    rebalance = _table(raw, "rebalance", _REBALANCE)
    venues = _table(raw, "venues", _VENUES)
    ensemble = _table(raw, "ensemble", _ENSEMBLE)
    cost = _table(raw, "cost", _COST)
    trend = _table(raw, "trend", _TREND)
    sizing = _table(raw, "sizing", _SIZING)
    risk = _table(raw, "risk", _RISK)
    dsl_raw = raw.get("dsl", {})
    if not isinstance(dsl_raw, dict):
        raise FastcastConfigError("dsl must be a table")
    _unknown(dsl_raw, _DSL, "dsl.")
    tiers = _tiers(dsl_raw.get("tiers", None))
    try:
        base_forecast = ForecastConfig()
        base_rebalance = RebalanceConfig()
        base_ensemble = EnsembleConfig()
        base_cost = CostConfig()
        base_sizing = SizingConfig()
        base_risk = _default_risk()
        base_dsl = _default_dsl()
        return FastcastConfig(
            forecast=ForecastConfig(
                model_id=_as_str(forecast, "model_id", base_forecast.model_id),
                context_len=_as_int(forecast, "context_len", base_forecast.context_len),
                horizon_bars=_as_int(forecast, "horizon_bars", base_forecast.horizon_bars),
                bar_minutes=_as_int(forecast, "bar_minutes", base_forecast.bar_minutes),
                vol_window=_as_int(forecast, "vol_window", base_forecast.vol_window),
                quantile_levels=_as_float_tuple(forecast, "quantile_levels", base_forecast.quantile_levels),
                cross_learning=_as_bool(forecast, "cross_learning", base_forecast.cross_learning),
                funding_as_target=_as_bool(forecast, "funding_as_target", base_forecast.funding_as_target),
            ),
            rebalance=RebalanceConfig(
                interval_minutes=_as_int(rebalance, "interval_minutes", base_rebalance.interval_minutes),
                signal_interval_bars=_as_int(
                    rebalance, "signal_interval_bars", base_rebalance.signal_interval_bars
                ),
            ),
            venues=VenuesConfig(
                crypto=_as_symbols(venues, "crypto", DEFAULT_CRYPTO),
                xyz=_as_symbols(venues, "xyz", DEFAULT_XYZ, allow_empty=True),
            ),
            ensemble=EnsembleConfig(
                momentum_lookback_bars=_as_int(
                    ensemble, "momentum_lookback_bars", base_ensemble.momentum_lookback_bars
                ),
                reversal_lookback_bars=_as_int(
                    ensemble, "reversal_lookback_bars", base_ensemble.reversal_lookback_bars
                ),
                health_window=_as_int(ensemble, "health_window", base_ensemble.health_window),
                health_min_observations=_as_int(
                    ensemble, "health_min_observations", base_ensemble.health_min_observations
                ),
                health_min_hit_rate=_as_float(ensemble, "health_min_hit_rate", base_ensemble.health_min_hit_rate),
                health_blowout_multiple=_as_float(
                    ensemble, "health_blowout_multiple", base_ensemble.health_blowout_multiple
                ),
            ),
            cost=CostConfig(
                funding_penalty=_as_bool(cost, "funding_penalty", base_cost.funding_penalty),
                adverse_entry_bps=_as_float(cost, "adverse_entry_bps", base_cost.adverse_entry_bps),
                inventory_skew=_as_float(cost, "inventory_skew", base_cost.inventory_skew),
                taker_fee_rate=_as_float(cost, "taker_fee_rate", base_cost.taker_fee_rate),
                maker_fee_rate=_as_float(cost, "maker_fee_rate", base_cost.maker_fee_rate),
                min_edge_rate=_as_float(cost, "min_edge_rate", base_cost.min_edge_rate),
                funding_cap=_as_float(cost, "funding_cap", base_cost.funding_cap),
                funding_deadband=_as_float(cost, "funding_deadband", base_cost.funding_deadband),
                funding_window_hours=_as_float(cost, "funding_window_hours", base_cost.funding_window_hours),
            ),
            trend=TrendConfig(ema_span=_as_int(trend, "ema_span", 48)),
            sizing=SizingConfig(
                target_vol=_as_float(sizing, "target_vol", base_sizing.target_vol),
                max_weight=_as_float(sizing, "max_weight", base_sizing.max_weight),
                max_gross=_as_float(sizing, "max_gross", base_sizing.max_gross),
                max_correlation=_as_float(sizing, "max_correlation", base_sizing.max_correlation),
                min_volume_usd=_as_float(sizing, "min_volume_usd", base_sizing.min_volume_usd),
                max_turnover=_as_float(sizing, "max_turnover", base_sizing.max_turnover),
                periods_per_year=_as_int(sizing, "periods_per_year", base_sizing.periods_per_year),
            ),
            risk=RiskLimits(
                daily_loss_halt=_as_float(risk, "daily_loss_halt", base_risk.daily_loss_halt),
                drawdown_halt=_as_float(risk, "drawdown_halt", base_risk.drawdown_halt),
                max_consecutive_losses=_as_int(risk, "max_consecutive_losses", base_risk.max_consecutive_losses),
                cooldown_minutes=_as_float(risk, "cooldown_minutes", base_risk.cooldown_minutes),
                max_entries_per_day=_as_int(risk, "max_entries_per_day", base_risk.max_entries_per_day),
            ),
            dsl=DslConfig(
                hard_stop_roe=_as_float(dsl_raw, "hard_stop_roe", base_dsl.hard_stop_roe),
                arm_roe=_as_float(dsl_raw, "arm_roe", base_dsl.arm_roe),
                timeout_days=_as_float(dsl_raw, "timeout_days", base_dsl.timeout_days),
                leverage=_as_float(dsl_raw, "leverage", base_dsl.leverage),
                tiers=tiers if tiers is not None else base_dsl.tiers,
            ),
        )
    except (FastcastConfigError, ValueError) as exc:
        if isinstance(exc, FastcastConfigError):
            raise
        raise FastcastConfigError(str(exc)) from exc


def _apply_env(cfg: FastcastConfig) -> FastcastConfig:
    risk_over: dict[str, Any] = {}
    dsl_over: dict[str, Any] = {}
    mapping = {
        "VOLCAST_FASTCAST_DAILY_LOSS_HALT": (risk_over, "daily_loss_halt", float),
        "VOLCAST_FASTCAST_DRAWDOWN_HALT": (risk_over, "drawdown_halt", float),
        "VOLCAST_FASTCAST_MAX_CONSECUTIVE_LOSSES": (risk_over, "max_consecutive_losses", int),
        "VOLCAST_FASTCAST_COOLDOWN_MINUTES": (risk_over, "cooldown_minutes", float),
        "VOLCAST_FASTCAST_MAX_ENTRIES_PER_DAY": (risk_over, "max_entries_per_day", int),
        "VOLCAST_FASTCAST_HARD_STOP_ROE": (dsl_over, "hard_stop_roe", float),
        "VOLCAST_FASTCAST_ARM_ROE": (dsl_over, "arm_roe", float),
        "VOLCAST_FASTCAST_TIMEOUT_DAYS": (dsl_over, "timeout_days", float),
        "VOLCAST_FASTCAST_LEVERAGE": (dsl_over, "leverage", float),
    }
    for key, (bucket, name, kind) in mapping.items():
        if key not in os.environ:
            continue
        raw = os.environ[key].strip()
        if raw == "":
            raise FastcastConfigError(f"{key} is empty")
        try:
            bucket[name] = int(raw) if kind is int else float(raw)
        except ValueError as exc:
            raise FastcastConfigError(f"{key} is not a number: {raw}") from exc
    if not risk_over and not dsl_over:
        return cfg
    try:
        risk = replace(cfg.risk, **risk_over) if risk_over else cfg.risk
        dsl = replace(cfg.dsl, **dsl_over) if dsl_over else cfg.dsl
        return replace(cfg, risk=risk, dsl=dsl)
    except (FastcastConfigError, ValueError) as exc:
        if isinstance(exc, FastcastConfigError):
            raise
        raise FastcastConfigError(str(exc)) from exc


def _table(raw: dict[str, Any], name: str, allowed: tuple[str, ...]) -> dict[str, Any]:
    block = raw.get(name, {})
    if not isinstance(block, dict):
        raise FastcastConfigError(f"{name} must be a table")
    _unknown(block, allowed, f"{name}.")
    return block


def _unknown(block: dict[str, Any], allowed: tuple[str, ...], prefix: str) -> None:
    extra = [k for k in block if k not in allowed]
    if extra:
        raise FastcastConfigError(f"unknown config key: {prefix}{extra[0]}")


def _tiers(raw: Any) -> tuple[RatchetTier, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise FastcastConfigError("dsl.tiers must be a non-empty array of tables")
    out: list[RatchetTier] = []
    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise FastcastConfigError(f"dsl.tiers[{i}] must be a table")
        _unknown(row, _TIER, f"dsl.tiers[{i}].")
        if "min_roe" not in row or "lock_fraction" not in row:
            raise FastcastConfigError(f"dsl.tiers[{i}] needs min_roe and lock_fraction")
        out.append(
            RatchetTier(
                min_roe=_as_float(row, "min_roe", 0.0),
                lock_fraction=_as_float(row, "lock_fraction", 0.0),
            )
        )
    return tuple(out)


def _as_str(block: dict[str, Any], key: str, default: str) -> str:
    if key not in block:
        return default
    value = block[key]
    if not isinstance(value, str) or not value.strip():
        raise FastcastConfigError(f"{key} must be a non-empty string")
    return value.strip()


def _as_bool(block: dict[str, Any], key: str, default: bool) -> bool:
    if key not in block:
        return default
    value = block[key]
    if not isinstance(value, bool):
        raise FastcastConfigError(f"{key} must be a bool")
    return value


def _as_float(block: dict[str, Any], key: str, default: float) -> float:
    if key not in block:
        return default
    value = block[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FastcastConfigError(f"{key} must be a number")
    return float(value)


def _as_int(block: dict[str, Any], key: str, default: int) -> int:
    if key not in block:
        return default
    value = block[key]
    if isinstance(value, bool) or isinstance(value, float) and not float(value).is_integer():
        raise FastcastConfigError(f"{key} must be an integer")
    if not isinstance(value, (int, float)):
        raise FastcastConfigError(f"{key} must be an integer")
    return int(value)


def _as_float_tuple(block: dict[str, Any], key: str, default: tuple[float, ...]) -> tuple[float, ...]:
    if key not in block:
        return default
    value = block[key]
    if not isinstance(value, list) or not value:
        raise FastcastConfigError(f"{key} must be a non-empty array of numbers")
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise FastcastConfigError(f"{key} must be a non-empty array of numbers")
        out.append(float(item))
    return tuple(out)


def _as_symbols(
    block: dict[str, Any],
    key: str,
    default: tuple[str, ...],
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if key not in block:
        return default
    return _symbols(key, _parse_symbols(block[key], key), allow_empty=allow_empty)


def _parse_symbols(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise FastcastConfigError(f"{path} must be an array of symbols")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise FastcastConfigError(f"{path} must be an array of symbols")
        out.append(item.strip())
    return tuple(out)


def _symbols(path: str, values: tuple[str, ...], *, allow_empty: bool = False) -> tuple[str, ...]:
    if not values and not allow_empty:
        raise FastcastConfigError(f"{path} must not be empty")
    if len(set(values)) != len(values):
        raise FastcastConfigError(f"{path} contains a duplicate symbol")
    return values


def _quantiles(levels: tuple[float, ...]) -> None:
    if len(set(levels)) != len(levels):
        raise FastcastConfigError("forecast.quantile_levels contains a duplicate")
    for level in levels:
        if not _finite(level) or not 0 < level < 1:
            raise FastcastConfigError("forecast.quantile_levels must lie in (0, 1)")
    needed = {0.1, 0.5, 0.9}
    if not needed.issubset(set(levels)):
        raise FastcastConfigError("forecast.quantile_levels must include 0.1, 0.5 and 0.9")


def _pos_int(path: str, value: int, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FastcastConfigError(f"{path} must be an integer >= {minimum}")


def _finite(value: float) -> bool:
    import math

    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
