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
The consecutive-loss count and the cooldown length are not in the strategy
brief; 3 losses and 60 minutes are the operational defaults, written in the
config so they are not hidden in the state machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import tomllib

from .dsl import DslConfig, RatchetTier, default_tiers
from .risk import RiskLimits

_TOP = ("forecast", "rebalance", "venues", "cost", "trend", "sizing", "risk", "dsl")
_FORECAST = (
    "model_id",
    "context_len",
    "horizon_bars",
    "bar_minutes",
    "vol_window",
    "quantile_levels",
    "cross_learning",
)
_REBALANCE = ("interval_minutes",)
_VENUES = ("crypto", "xyz")
_COST = ("funding_penalty", "adverse_entry_bps", "inventory_skew")
_TREND = ("ema_span",)
_SIZING = ("target_vol", "max_weight", "periods_per_year")
_RISK = (
    "daily_loss_halt",
    "drawdown_halt",
    "max_consecutive_losses",
    "cooldown_minutes",
    "max_entries_per_day",
)
_DSL = ("hard_stop_roe", "arm_roe", "timeout_days", "leverage", "tiers")
_TIER = ("min_roe", "lock_fraction")

# 15-minute bars, 24/7. 365 * 24 * 4. The equity research sizer assumes 252
# daily bars; Fastcast passes this count instead.
_PERIODS_15M = 365 * 24 * 4

DEFAULT_CRYPTO = ("BTC", "ETH", "SOL")
DEFAULT_XYZ = ("xyz:AAPL", "xyz:MSFT", "xyz:NVDA", "xyz:AMZN", "xyz:TSLA", "xyz:GOOGL", "xyz:META")


class FastcastConfigError(ValueError):
    """The Fastcast TOML (or an env override of it) failed validation."""


@dataclass(frozen=True)
class ForecastConfig:
    model_id: str = "amazon/chronos-3-base"
    context_len: int = 256
    horizon_bars: int = 4
    bar_minutes: int = 15
    vol_window: int = 20
    quantile_levels: tuple[float, ...] = (0.1, 0.5, 0.9)
    cross_learning: bool = False


@dataclass(frozen=True)
class RebalanceConfig:
    interval_minutes: int = 15


@dataclass(frozen=True)
class VenuesConfig:
    crypto: tuple[str, ...] = DEFAULT_CRYPTO
    xyz: tuple[str, ...] = DEFAULT_XYZ


@dataclass(frozen=True)
class CostConfig:
    funding_penalty: bool = True
    adverse_entry_bps: float = 8.0
    inventory_skew: float = 0.5


@dataclass(frozen=True)
class TrendConfig:
    ema_span: int = 48


@dataclass(frozen=True)
class SizingConfig:
    target_vol: float = 0.15
    max_weight: float = 0.25
    periods_per_year: int = _PERIODS_15M


@dataclass(frozen=True)
class FastcastConfig:
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    rebalance: RebalanceConfig = field(default_factory=RebalanceConfig)
    venues: VenuesConfig = field(default_factory=VenuesConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    trend: TrendConfig = field(default_factory=TrendConfig)
    sizing: SizingConfig = field(default_factory=SizingConfig)
    risk: RiskLimits = field(default_factory=RiskLimits)
    dsl: DslConfig = field(default_factory=DslConfig)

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
    if cfg.rebalance.interval_minutes != fc.bar_minutes:
        raise FastcastConfigError("rebalance.interval_minutes must equal forecast.bar_minutes")

    _symbols("venues.crypto", cfg.venues.crypto)
    _symbols("venues.xyz", cfg.venues.xyz)
    overlap = set(cfg.venues.crypto) & set(cfg.venues.xyz)
    if overlap:
        raise FastcastConfigError(f"symbol listed in both venues: {sorted(overlap)[0]}")

    if not isinstance(cfg.cost.funding_penalty, bool):
        raise FastcastConfigError("cost.funding_penalty must be a bool")
    if not _finite(cfg.cost.adverse_entry_bps) or cfg.cost.adverse_entry_bps < 0:
        raise FastcastConfigError("cost.adverse_entry_bps must be >= 0")
    if not _finite(cfg.cost.inventory_skew) or cfg.cost.inventory_skew < 0:
        raise FastcastConfigError("cost.inventory_skew must be >= 0")

    _pos_int("trend.ema_span", cfg.trend.ema_span, minimum=2)

    if not _finite(cfg.sizing.target_vol) or cfg.sizing.target_vol <= 0:
        raise FastcastConfigError("sizing.target_vol must be positive")
    if not _finite(cfg.sizing.max_weight) or not 0 < cfg.sizing.max_weight <= 1:
        raise FastcastConfigError("sizing.max_weight must be in (0, 1]")
    _pos_int("sizing.periods_per_year", cfg.sizing.periods_per_year)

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
        return FastcastConfig(
            forecast=ForecastConfig(
                model_id=_as_str(forecast, "model_id", "amazon/chronos-3-base"),
                context_len=_as_int(forecast, "context_len", 256),
                horizon_bars=_as_int(forecast, "horizon_bars", 4),
                bar_minutes=_as_int(forecast, "bar_minutes", 15),
                vol_window=_as_int(forecast, "vol_window", 20),
                quantile_levels=_as_float_tuple(forecast, "quantile_levels", (0.1, 0.5, 0.9)),
                cross_learning=_as_bool(forecast, "cross_learning", False),
            ),
            rebalance=RebalanceConfig(
                interval_minutes=_as_int(rebalance, "interval_minutes", 15),
            ),
            venues=VenuesConfig(
                crypto=_as_symbols(venues, "crypto", DEFAULT_CRYPTO),
                xyz=_as_symbols(venues, "xyz", DEFAULT_XYZ),
            ),
            cost=CostConfig(
                funding_penalty=_as_bool(cost, "funding_penalty", True),
                adverse_entry_bps=_as_float(cost, "adverse_entry_bps", 8.0),
                inventory_skew=_as_float(cost, "inventory_skew", 0.5),
            ),
            trend=TrendConfig(ema_span=_as_int(trend, "ema_span", 48)),
            sizing=SizingConfig(
                target_vol=_as_float(sizing, "target_vol", 0.15),
                max_weight=_as_float(sizing, "max_weight", 0.25),
                periods_per_year=_as_int(sizing, "periods_per_year", _PERIODS_15M),
            ),
            risk=RiskLimits(
                daily_loss_halt=_as_float(risk, "daily_loss_halt", 0.15),
                drawdown_halt=_as_float(risk, "drawdown_halt", 0.25),
                max_consecutive_losses=_as_int(risk, "max_consecutive_losses", 3),
                cooldown_minutes=_as_float(risk, "cooldown_minutes", 60.0),
                max_entries_per_day=_as_int(risk, "max_entries_per_day", 8),
            ),
            dsl=DslConfig(
                hard_stop_roe=_as_float(dsl_raw, "hard_stop_roe", -0.15),
                arm_roe=_as_float(dsl_raw, "arm_roe", 0.08),
                timeout_days=_as_float(dsl_raw, "timeout_days", 7.0),
                leverage=_as_float(dsl_raw, "leverage", 1.0),
                tiers=tiers if tiers is not None else default_tiers(),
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


def _as_symbols(block: dict[str, Any], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    if key not in block:
        return default
    return _symbols(key, _parse_symbols(block[key], key))


def _parse_symbols(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise FastcastConfigError(f"{path} must be an array of symbols")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise FastcastConfigError(f"{path} must be an array of symbols")
        out.append(item.strip())
    return tuple(out)


def _symbols(path: str, values: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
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
