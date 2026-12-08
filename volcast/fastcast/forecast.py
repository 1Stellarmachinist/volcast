"""Chronos-3 frame builder and close forecast.

The research engine in ``volcast.forecast`` is Chronos-2 (``Chronos2Pipeline``,
checkpoint ``amazon/chronos-2``). It forecasts a single log-return series and
does not take funding or calendar covariates. Fastcast does not call it.

Chronos-3 (``Chronos3Pipeline``, checkpoint ``amazon/chronos-3-base``, released
December 2026) is multivariate and covariate-aware. This module builds the
long-format frames that ``predict_df`` expects and reads the close log-return
back out as an expected return and a predicted close. The pipeline is injected
by the caller. Nothing here imports ``chronos`` or ``torch``.

Frame contract, one row-group per symbol:

* targets (joint, multivariate): open/high/low/close/volume log-returns
  and realised vol. Funding is included only when
  ``forecast.funding_as_target`` is true and every symbol has its own
  per-bar rate. The default is false: a rate copied onto every bar is not
  a covariate, and the cost filter is where funding belongs.
* known-future covariates, present in both frames: hour and day-of-week
  sin/cos on the UTC clock
* funding is never a future covariate. The next print is not known.

The consumed signal is the sum of median close log-returns over the horizon,
which is the expected log-return. ``close_hat = close * exp(mu)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import realised_vol
from ..utils import safe_sigma
from .config import FastcastConfig

# Gaussian z for the 90% quantile. Same conversion volcast.forecast uses to
# turn a q90-q10 spread into a sigma without a separate calibration fit.
_Q90_Z = 1.2815515655446004

_PRICE_TARGETS = (
    "log_return_open",
    "log_return_high",
    "log_return_low",
    "log_return_close",
    "log_return_volume",
    "realized_vol",
)
_CALENDAR = ("hour_sin", "hour_cos", "dow_sin", "dow_cos")
_VENUES = ("crypto", "xyz")


class ChronosUnavailable(RuntimeError):
    """Raised when a forecast is requested without an injected Chronos-3 pipeline."""


@dataclass(frozen=True)
class SymbolBars:
    """OHLCV for one symbol, plus an optional per-bar funding rate.

    ``bars`` is indexed by bar open time (timezone-aware) and has columns
    ``open, high, low, close, volume``. ``funding``, when given, is the rate
    longs pay shorts over that one bar, aligned to the same index.
    """

    symbol: str
    venue: str
    bars: pd.DataFrame
    funding: pd.Series | None = None


@dataclass(frozen=True)
class ChronosFrames:
    context: pd.DataFrame
    future: pd.DataFrame
    targets: tuple[str, ...]
    funding_observed: bool
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class CloseForecast:
    symbol: str
    venue: str
    mu: float
    sigma_h: float
    close: float
    close_hat: float
    horizon: int
    engine: str = "chronos-3"


def build_chronos_frames(panels: list[SymbolBars], cfg: FastcastConfig) -> ChronosFrames:
    """Build ``context`` and ``future`` dataframes for one ``predict_df`` call.

    Every panel in the call must share a venue. ``forecast_closes`` groups
    first so a crypto name and a stock perp are not one multivariate batch.
    """
    if not panels:
        raise ValueError("no bars to forecast")
    venues = {p.venue for p in panels}
    if venues - set(_VENUES):
        raise ValueError(f"unknown venue: {sorted(venues - set(_VENUES))[0]}")
    if len(venues) != 1:
        raise ValueError("build_chronos_frames takes one venue at a time")
    symbols = [p.symbol for p in panels]
    if len(set(symbols)) != len(symbols):
        raise ValueError("duplicate symbol in forecast panels")

    want_funding = bool(cfg.forecast.funding_as_target)
    funding_observed = want_funding and all(p.funding is not None for p in panels)
    if want_funding and any(p.funding is not None for p in panels) and not funding_observed:
        missing = [p.symbol for p in panels if p.funding is None]
        raise ValueError(f"funding missing for {missing[0]}; refusing to mix funded and unfunded names")

    targets = _PRICE_TARGETS + (("funding",) if funding_observed else ())
    contexts: list[pd.DataFrame] = []
    futures: list[pd.DataFrame] = []
    step = pd.Timedelta(minutes=cfg.forecast.bar_minutes)

    for panel in panels:
        features = _feature_frame(panel, cfg, with_funding=funding_observed)
        features = features.iloc[-int(cfg.forecast.context_len) :]
        if len(features) < 8:
            raise ValueError(f"{panel.symbol}: not enough bars after warmup for a Chronos context")
        contexts.append(_long(panel.symbol, features))
        future_index = pd.date_range(
            features.index[-1] + step,
            periods=cfg.forecast.horizon_bars,
            freq=step,
        )
        futures.append(_long(panel.symbol, _calendar(future_index)))

    return ChronosFrames(
        context=pd.concat(contexts, ignore_index=True),
        future=pd.concat(futures, ignore_index=True),
        targets=targets,
        funding_observed=funding_observed,
        symbols=tuple(symbols),
    )


def forecast_closes(
    panels: list[SymbolBars],
    cfg: FastcastConfig,
    pipeline: object | None = None,
) -> list[CloseForecast]:
    """Forecast the close ``horizon_bars`` ahead.

    ``pipeline`` must be a Chronos-3 pipeline (or a test double) with
    ``predict_df``. One call is made per venue, with ``cross_learning`` taken
    from the config, so the two books do not share a batch unless asked.
    """
    if pipeline is None:
        raise ChronosUnavailable(
            "Chronos-3 is not bundled. Pass a Chronos3Pipeline "
            f"({cfg.forecast.model_id}). volcast.forecast.chronos_forecast is "
            "Chronos-2, univariate, and is not used by Fastcast."
        )
    if not hasattr(pipeline, "predict_df"):
        raise ChronosUnavailable("pipeline has no predict_df; expected Chronos3Pipeline")

    grouped: dict[str, list[SymbolBars]] = {}
    for panel in panels:
        grouped.setdefault(panel.venue, []).append(panel)

    out: list[CloseForecast] = []
    for group in grouped.values():
        frames = build_chronos_frames(group, cfg)
        pred = pipeline.predict_df(
            frames.context,
            future_df=frames.future,
            prediction_length=cfg.forecast.horizon_bars,
            quantile_levels=list(cfg.forecast.quantile_levels),
            id_column="id",
            timestamp_column="timestamp",
            target=list(frames.targets),
            cross_learning=cfg.forecast.cross_learning,
        )
        if not isinstance(pred, pd.DataFrame):
            raise RuntimeError("predict_df did not return a DataFrame")
        by_symbol = {panel.symbol: panel for panel in group}
        for symbol in frames.symbols:
            mu, sigma_h = _read_close_forecast(pred, symbol, cfg.forecast.horizon_bars)
            last = float(by_symbol[symbol].bars["close"].iloc[-1])
            if not math.isfinite(last) or last <= 0:
                raise ValueError(f"{symbol}: close must be finite and positive")
            out.append(
                CloseForecast(
                    symbol=symbol,
                    venue=by_symbol[symbol].venue,
                    mu=mu,
                    sigma_h=sigma_h,
                    close=last,
                    close_hat=last * math.exp(mu),
                    horizon=cfg.forecast.horizon_bars,
                )
            )
    return out


def _feature_frame(panel: SymbolBars, cfg: FastcastConfig, *, with_funding: bool) -> pd.DataFrame:
    bars = _bars(panel, cfg)
    log_px = np.log(bars[["open", "high", "low", "close"]])
    rets = log_px.diff()
    vol_ret = np.log1p(bars["volume"]).diff()
    rv = realised_vol(rets[["close"]], cfg.forecast.vol_window)["close"]
    frame = pd.DataFrame(
        {
            "log_return_open": rets["open"],
            "log_return_high": rets["high"],
            "log_return_low": rets["low"],
            "log_return_close": rets["close"],
            "log_return_volume": vol_ret,
            "realized_vol": rv,
        },
        index=bars.index,
    )
    if with_funding:
        funding = panel.funding.reindex(bars.index)
        if not funding.notna().all():
            raise ValueError(f"{panel.symbol}: funding does not cover every bar")
        frame["funding"] = funding.astype(float)
    frame = pd.concat([frame, _calendar(bars.index)], axis=1)

    finite = frame[list(_PRICE_TARGETS)].notna().all(axis=1)
    if not bool(finite.any()):
        raise ValueError(f"{panel.symbol}: no finite feature rows")
    first = int(np.argmax(finite.to_numpy()))
    tail = frame.iloc[first:]
    if not bool(tail[list(_PRICE_TARGETS)].notna().to_numpy().all()):
        raise ValueError(f"{panel.symbol}: feature gap after warmup; Chronos requires a regular context")
    return tail


def _bars(panel: SymbolBars, cfg: FastcastConfig) -> pd.DataFrame:
    bars = panel.bars
    needed = {"open", "high", "low", "close", "volume"}
    if not needed.issubset(bars.columns):
        raise ValueError(f"{panel.symbol}: bars need columns {sorted(needed)}")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError(f"{panel.symbol}: bars index must be a DatetimeIndex")
    if bars.index.tz is None:
        raise ValueError(f"{panel.symbol}: bars index must be timezone-aware")
    if not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError(f"{panel.symbol}: bars index must be strictly increasing")
    step = pd.Timedelta(minutes=cfg.forecast.bar_minutes)
    deltas = bars.index.to_series().diff().iloc[1:]
    if len(deltas) and not bool((deltas == step).all()):
        raise ValueError(f"{panel.symbol}: bars are not a regular {cfg.forecast.bar_minutes}-minute grid")
    out = bars.loc[:, ["open", "high", "low", "close", "volume"]].astype(float)
    ohlc = out[["open", "high", "low", "close"]].to_numpy()
    if not np.isfinite(ohlc).all() or bool((ohlc <= 0).any()):
        raise ValueError(f"{panel.symbol}: OHLC must be finite and positive")
    if (out["volume"] < 0).any():
        raise ValueError(f"{panel.symbol}: volume must be >= 0")
    return out


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    utc = index.tz_convert("UTC")
    minutes = utc.hour * 60 + utc.minute
    hour = 2.0 * math.pi * minutes / (24.0 * 60.0)
    dow = 2.0 * math.pi * utc.dayofweek.to_numpy(dtype=float) / 7.0
    return pd.DataFrame(
        {
            "hour_sin": np.sin(hour),
            "hour_cos": np.cos(hour),
            "dow_sin": np.sin(dow),
            "dow_cos": np.cos(dow),
        },
        index=index,
    )


def _long(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.reset_index(names="timestamp")
    out.insert(0, "id", symbol)
    return out


def _read_close_forecast(pred: pd.DataFrame, symbol: str, horizon: int) -> tuple[float, float]:
    if "id" not in pred.columns:
        raise RuntimeError("predict_df result has no id column")
    sub = pred[pred["id"] == symbol]
    if "target_name" in sub.columns:
        sub = sub[sub["target_name"] == "log_return_close"]
    if "timestamp" in sub.columns:
        sub = sub.sort_values("timestamp")
    if len(sub) < horizon:
        raise RuntimeError(f"{symbol}: Chronos-3 did not return {horizon} close steps")
    sub = sub.iloc[:horizon]
    if "predictions" in sub.columns:
        median = sub["predictions"].to_numpy(dtype=float)
    elif "0.5" in sub.columns:
        median = sub["0.5"].to_numpy(dtype=float)
    else:
        raise RuntimeError(f"{symbol}: Chronos-3 result has no median close path")
    if not np.isfinite(median).all():
        raise RuntimeError(f"{symbol}: non-finite close forecast")
    mu = float(np.sum(median))

    if {"0.1", "0.9"}.issubset(sub.columns):
        spread = (sub["0.9"].to_numpy(dtype=float) - sub["0.1"].to_numpy(dtype=float)) / (2.0 * _Q90_Z)
        sigma_h = safe_sigma(float(np.sqrt(np.nansum(np.square(spread)))))
    else:
        sigma_h = safe_sigma(float("nan"))
    return mu, sigma_h
