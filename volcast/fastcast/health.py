"""Model-health gate for one forecast leg.

A leg is off until it has ``min_observations`` scored holds. After that it
stays on only when two things are true together: the sign of the prediction
agreed with the realized return at least ``min_hit_rate`` of the time, and
the sum of ``sign(prediction) * realized`` over the window is positive.
A root-mean-square error larger than ``blowout_multiple`` times the
realized standard deviation turns the leg off even if the hit rate is fine.
That is the silent-degradation halt.

The gate scores forecasts. It does not need a fill. Until a leg qualifies,
its weight is 0 and the book does not trade that leg. A fresh process is
flat on purpose: this sample did not show an unconditional edge.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class LegHealth:
    leg: str
    observations: int
    hit_rate: float | None
    signed_return: float
    rmse: float | None
    weight: float
    reason: str


class ForecastHealth:
    """Rolling health for the legs ``momentum``, ``reversal``, and ``chronos``."""

    def __init__(
        self,
        *,
        window: int = 14,
        min_observations: int = 14,
        min_hit_rate: float = 0.50,
        blowout_multiple: float = 3.0,
    ) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 2:
            raise ValueError("health window must be an int >= 2")
        if isinstance(min_observations, bool) or not isinstance(min_observations, int):
            raise ValueError("min_observations must be an int")
        if not 1 <= min_observations <= window:
            raise ValueError("min_observations must be in [1, window]")
        if not math.isfinite(min_hit_rate) or not 0 < float(min_hit_rate) <= 1:
            raise ValueError("min_hit_rate must be in (0, 1]")
        if not math.isfinite(blowout_multiple) or float(blowout_multiple) <= 0:
            raise ValueError("blowout_multiple must be positive")
        self.window = int(window)
        self.min_observations = int(min_observations)
        self.min_hit_rate = float(min_hit_rate)
        self.blowout_multiple = float(blowout_multiple)
        self._obs: dict[str, deque[tuple[float, float]]] = {}

    def record(self, leg: str, predicted: float, realized: float) -> None:
        """Score one hold of one leg. ``predicted`` and ``realized`` are returns."""
        name = _leg(leg)
        if not _finite(predicted) or not _finite(realized):
            raise ValueError("predicted and realized must be finite")
        bucket = self._obs.setdefault(name, deque(maxlen=self.window))
        bucket.append((float(predicted), float(realized)))

    def weight(self, leg: str) -> float:
        return self.status(leg).weight

    def status(self, leg: str) -> LegHealth:
        name = _leg(leg)
        rows = tuple(self._obs.get(name, ()))
        n = len(rows)
        if n == 0:
            return LegHealth(name, 0, None, 0.0, None, 0.0, "no forecasts scored")
        signed = 0.0
        hits = 0
        scored = 0
        sq = 0.0
        realized_values: list[float] = []
        for predicted, realized in rows:
            realized_values.append(realized)
            sq += (predicted - realized) ** 2
            if predicted == 0.0 or realized == 0.0:
                continue
            scored += 1
            good = (predicted > 0) == (realized > 0)
            hits += int(good)
            signed += (1.0 if predicted > 0 else -1.0) * realized
        rmse = math.sqrt(sq / n)
        hit_rate = (hits / scored) if scored else None
        if n < self.min_observations:
            return LegHealth(name, n, hit_rate, signed, rmse, 0.0, "warming up")
        sigma = _std(realized_values)
        if sigma > 0 and rmse > self.blowout_multiple * sigma:
            return LegHealth(name, n, hit_rate, signed, rmse, 0.0, "forecast error blowout")
        if hit_rate is None or hit_rate < self.min_hit_rate:
            return LegHealth(name, n, hit_rate, signed, rmse, 0.0, "hit rate below the floor")
        if signed <= 0:
            return LegHealth(name, n, hit_rate, signed, rmse, 0.0, "trailing signed return is not positive")
        return LegHealth(name, n, hit_rate, signed, rmse, 1.0, "leg on")


def _leg(leg: str) -> str:
    if not isinstance(leg, str) or not leg.strip():
        raise ValueError("leg name is required")
    return leg.strip()


def _finite(value: float) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(var)
