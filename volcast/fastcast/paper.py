"""Paper runner for the crypto Fastcast book.

Simulates the 15-minute risk loop and the daily signal refresh against
public Kalshi marks. Fills are local: the mark, plus the profile's taker
fee (0.12%). Nothing in this module places a live order.

``KalshiPerpClient`` is constructed with ``dry_run=True`` and ``allow_live``
left false. Its transport is replaced with one that refuses every send, so a
later edit cannot turn a paper fill into an HTTP order. Public candles,
marks, and funding estimates come from ``KalshiPerpData``, which only issues
unauthenticated GETs. The runner starts with no API key. If
``VOLCAST_KALSHI_API_KEY`` and ``VOLCAST_KALSHI_PRIVATE_KEY_PATH`` are both
set, those are the only credentials it will read, and they still do not
turn dry-run off.

Each cycle appends ``fastcast-fills.jsonl``, ``fastcast-equity.jsonl``, and
``fastcast-health.jsonl``, and rewrites ``fastcast-positions.json``. That
directory is ``FASTTRADE_OUT``, the same folder the research API reads.
Restarting loads the position snapshot (or the newest health record if the
snapshot is missing) and replays any fills that were appended after it.

Chronos is optional. If ``chronos`` is not installed the leg is skipped and
the other two legs still get scored. A fresh book is flat until a leg has
its health window of scored holds. Scoring uses prices, not fills.

::

    python -m volcast.fastcast.paper
    python -m volcast.fastcast.paper --once
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..kalshi_client import KalshiAuthError, KalshiCredentials
from ..kalshi_perp import (
    KalshiPerpClient,
    KalshiPerpData,
    PerpMarket,
    PerpOrderRequest,
)
from .clock import ensure_aware
from .config import FastcastConfig, load_fastcast_config
from .cost import funding_per_bar_from_window
from .dsl import DslBook, DslPhase, ExitReason, Side
from .ensemble import build_signal, lookback_expected_return
from .forecast import SymbolBars, forecast_closes
from .health import ForecastHealth
from .risk import GateStatus, RiskGate, RiskGateError
from .strategy import MarketState, plan_targets
from .trend import ema

FILLS_NAME = "fastcast-fills.jsonl"
EQUITY_NAME = "fastcast-equity.jsonl"
POSITIONS_NAME = "fastcast-positions.json"
HEALTH_NAME = "fastcast-health.jsonl"

# Same default the research routes use. Override with FASTTRADE_OUT.
_DEFAULT_OUT = r"C:\Users\Daniel\fasttrade\live\out"
_LEGS = ("momentum", "reversal", "chronos")
_HALT = {GateStatus.DAILY_HALT, GateStatus.DRAWDOWN_HALT}
_EXIT_REASON = {
    ExitReason.HARD_STOP: "stop",
    ExitReason.RATCHET: "ratchet",
    ExitReason.TIMEOUT: "timeout",
}


class _RefuseTransport:
    """Order path that cannot reach the network."""

    def send(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "Fastcast paper refuses to send an order. dry_run stays True and "
            "allow_live stays false."
        )


def default_data_dir() -> Path:
    """Directory the runner writes and ``/api/research`` reads."""
    return Path(os.environ.get("FASTTRADE_OUT", _DEFAULT_OUT))


def make_paper_client(equity: float = 1000.0) -> KalshiPerpClient:
    """A perp client that cannot place a live order.

    Credentials are optional. When both Kalshi env vars are present they are
    read and then ignored for trading: ``dry_run`` is hardcoded True and
    ``allow_live`` is not passed.
    """
    cash = round(float(equity), 2)
    if cash <= 0 or abs(cash * 100 - round(cash * 100)) > 1e-6:
        raise ValueError("paper equity must be a positive amount on a 0.01 grid")
    client = KalshiPerpClient(_optional_credentials(), dry_run=True, paper_balance=cash)
    lock_paper_client(client)
    return client


def lock_paper_client(client: KalshiPerpClient) -> None:
    """Force the paper flags and a transport that rejects every send."""
    if not isinstance(client, KalshiPerpClient):
        raise TypeError("paper runner requires a KalshiPerpClient")
    if client.dry_run is not True or getattr(client, "allow_live", False) is not False:
        raise RuntimeError(
            "Fastcast paper refuses a live client. Construct KalshiPerpClient with "
            "dry_run=True and do not set allow_live."
        )
    client.dry_run = True
    client.allow_live = False
    client._transport = _RefuseTransport()


def _optional_credentials() -> KalshiCredentials | None:
    key = os.environ.get("VOLCAST_KALSHI_API_KEY", "").strip()
    path = os.environ.get("VOLCAST_KALSHI_PRIVATE_KEY_PATH", "").strip()
    if not key or not path:
        return None
    try:
        return KalshiCredentials.from_env()
    except KalshiAuthError:
        return None


def round_price(price: float) -> float:
    """Perp prices are multiples of 0.0001 dollars per contract."""
    return round(round(float(price) / 0.0001) * 0.0001, 4)


def round_qty(qty: float) -> float:
    """Contract counts are multiples of 0.01."""
    return round(round(float(qty) / 0.01) * 0.01, 2)


def mark_price(market: PerpMarket) -> float | None:
    """A public mark. Settlement mark, then last trade, then the bid/ask mid."""
    for value in (
        market.settlement_mark_price.price,
        market.last_price,
        market.reference_price.price,
    ):
        if value is not None and value > 0 and math.isfinite(value):
            return float(value)
    if market.bid and market.ask and market.bid > 0 and market.ask > 0:
        return (float(market.bid) + float(market.ask)) / 2.0
    return None


@dataclass
class Lot:
    ticker: str
    qty: float
    entry: float
    opened_at: datetime
    open_fees: float
    peak_roe: float = 0.0
    phase: str = "phase1"
    stop_roe: float = -0.15
    locked_roe: float = 0.0
    tier: int | None = None
    last_roe: float = 0.0
    last_mark: float = 0.0

    @property
    def side(self) -> str:
        return "long" if self.qty > 0 else "short"


@dataclass
class CycleInput:
    """One clock tick. ``closes`` is set only when the daily signal can refresh."""

    now: datetime
    marks: dict[str, float]
    closes: pd.DataFrame | None = None
    volume_usd: dict[str, float] = field(default_factory=dict)
    funding_rate: dict[str, float] = field(default_factory=dict)


@dataclass
class _Paths:
    root: Path

    @property
    def fills(self) -> Path:
        return self.root / FILLS_NAME

    @property
    def equity(self) -> Path:
        return self.root / EQUITY_NAME

    @property
    def positions(self) -> Path:
        return self.root / POSITIONS_NAME

    @property
    def health(self) -> Path:
        return self.root / HEALTH_NAME


class PaperSession:
    """The book, the journal, and one 15-minute step.

    Pass ``data`` and ``cycle`` in tests. The CLI builds both from
    ``KalshiPerpData`` and the wall clock.
    """

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        equity: float = 1000.0,
        cfg: FastcastConfig | None = None,
        config_path: Path | None = None,
        client: KalshiPerpClient | None = None,
        data: KalshiPerpData | None = None,
        chronos_pipeline: object | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.paths = _Paths(Path(data_dir) if data_dir is not None else default_data_dir())
        self.cfg = cfg if cfg is not None else _load_cfg(config_path)
        self.fee_rate = float(self.cfg.cost.taker_fee_rate)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.chronos_pipeline = chronos_pipeline
        self.chronos_note = "skipped: chronos is not installed"
        start = round(float(equity), 2)
        if start <= 0:
            raise ValueError("starting equity must be positive")
        self.start_equity = start
        self.cash = start
        self.equity_peak = start
        self.funding_paid = 0.0
        self.fees_paid = 0.0
        self.lots: dict[str, Lot] = {}
        self.pending: dict[str, Any] | None = None
        self.last_signal: datetime | None = None
        self.last_cycle: datetime | None = None
        self.applied_fill_id = 0
        self.next_fill_id = 1
        self._pending_rows: list[dict[str, Any]] = []
        self.health = _new_health(self.cfg)
        self.book = DslBook(self.cfg.dsl)
        self.gate: RiskGate | None = None
        self.client = client if client is not None else make_paper_client(start)
        lock_paper_client(self.client)
        self.data = data if data is not None else KalshiPerpData()
        self.load()

    def run_once(self, cycle: CycleInput | None = None) -> None:
        """One risk check, and a signal refresh when the daily bar is due."""
        if cycle is None:
            now = ensure_aware(self.clock())
            cycle = fetch_cycle(self.data, self.cfg, now, need_closes=self._signal_due(now))
        self.run_cycle(cycle)

    def run_cycle(self, cycle: CycleInput) -> None:
        now = ensure_aware(cycle.now)
        marks = self._remember(cycle.marks)
        self._ensure_gate(now)
        try:
            self._accrue_funding(marks, cycle.funding_rate, now)
            self._apply_stops(marks, now)
            self._mark_gate(marks, now)
            if self.gate is not None and self.gate.snapshot(now).status in _HALT:
                self._flatten(marks, now)
            if self._signal_due(now) and cycle.closes is not None and not cycle.closes.empty:
                weights = self._refresh_signal(cycle, marks, now)
                self.trade_toward(weights, marks, now)
                self.last_signal = now
            self._mark_gate(marks, now)
        finally:
            # A crash before this line loses the cycle. A crash after the
            # fills are appended is repaired on the next load.
            self.last_cycle = now
            self._write_cycle(marks, now)

    def simulate_fill(
        self,
        ticker: str,
        side: str,
        qty: float,
        price: float,
        reason: str,
        now: datetime,
    ) -> None:
        """Apply one local fill. ``side`` is ``bid`` (buy) or ``ask`` (sell).

        This is the accounting primitive. It does not consult the entry cap;
        ``trade_toward`` does that. The fee is ``taker_fee_rate`` times notional.
        """
        now = ensure_aware(now)
        self._ensure_gate(now)
        delta = float(qty) if side == "bid" else -float(qty)
        self._fill_delta(ticker, delta, price, reason, now)

    def trade_toward(self, weights: Mapping[str, float], marks: Mapping[str, float], now: datetime) -> None:
        """Move the book to ``weights`` (fraction of equity) at the mark."""
        now = ensure_aware(now)
        marked = self._remember(marks)
        equity = self.mark_equity(marked)
        if equity <= 0:
            return
        targets: dict[str, float] = {}
        for ticker, weight in weights.items():
            px = marked.get(ticker)
            if px is None or px <= 0:
                continue
            targets[str(ticker)] = round_qty(float(weight) * equity / float(px))
        for ticker, lot in self.lots.items():
            if ticker not in targets and lot.last_mark > 0:
                targets[ticker] = 0.0
        order = sorted(targets, key=lambda t: abs(targets[t] - self._qty(t)), reverse=True)
        for ticker in order:
            px = marked.get(ticker) or self.lots.get(ticker, Lot(ticker, 0, 0, now, 0)).last_mark
            if px <= 0:
                continue
            self._move_to(ticker, targets[ticker], px, now)

    def mark_equity(self, marks: Mapping[str, float] | None = None) -> float:
        marked = self._remember(marks or {})
        value = self.cash
        for lot in self.lots.values():
            px = marked.get(lot.ticker) or lot.last_mark
            if px > 0:
                value += lot.qty * px
        return float(value)

    def status_line(self) -> str:
        equity = self.mark_equity()
        return (
            f"equity {equity:.2f}  net {equity - self.start_equity:.2f}  "
            f"positions {len(self.lots)}  fees {self.fees_paid:.2f}  "
            f"funding {self.funding_paid:.2f}  {self.chronos_note}"
        )

    def load(self) -> None:
        """Resume from the newer of the position snapshot and the last health line.

        Fills appended after that watermark are applied once, then the snapshot
        is rewritten so the next process does not apply them again.
        """
        snap = _read_json(self.paths.positions)
        health_rows = _read_jsonl(self.paths.health)
        health = health_rows[-1] if health_rows else None
        state = _newer_book_state(snap, health)
        if isinstance(state, dict):
            self._restore_state(state)
        if self._replay_unapplied_fills():
            self._save_snapshot(self.last_cycle or ensure_aware(self.clock()))

    def _restore_state(self, state: Mapping[str, Any]) -> None:
        self.start_equity = float(state.get("start_equity", self.start_equity))
        self.cash = float(state.get("cash", self.cash))
        self.equity_peak = float(state.get("equity_peak", self.equity_peak))
        self.funding_paid = float(state.get("funding_paid", 0.0))
        self.fees_paid = float(state.get("fees_paid", 0.0))
        self.applied_fill_id = int(state.get("applied_fill_id", 0))
        self.next_fill_id = int(state.get("next_fill_id", self.applied_fill_id + 1))
        self.pending = state.get("pending") if isinstance(state.get("pending"), dict) else None
        self.last_signal = _parse_time(state.get("last_signal"))
        self.last_cycle = _parse_time(state.get("last_cycle"))
        self.chronos_note = str(state.get("chronos_note") or self.chronos_note)
        self.lots = {}
        self.book = DslBook(self.cfg.dsl)
        for row in state.get("lots") or []:
            if isinstance(row, dict):
                lot = _lot_from_row(row)
                if lot is not None and abs(lot.qty) >= 0.01:
                    self.lots[lot.ticker] = lot
                    self._dsl_fresh(lot)
                    self._dsl_copy_back(lot)
        self.health = _new_health(self.cfg)
        obs = state.get("health_observations") or {}
        if isinstance(obs, dict):
            for leg, pairs in obs.items():
                if not isinstance(pairs, list):
                    continue
                for pair in pairs:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        self.health.record(str(leg), float(pair[0]), float(pair[1]))
        gate = state.get("gate")
        if isinstance(gate, dict):
            self.gate = _restore_gate(self.cfg, gate)
        self._sync_fill_cursor()

    def _replay_unapplied_fills(self) -> int:
        """A crash can append a fill before the snapshot is replaced. Apply it once."""
        applied = 0
        for row in _read_jsonl(self.paths.fills):
            fill_id = row.get("id")
            if not isinstance(fill_id, int) or fill_id <= self.applied_fill_id:
                continue
            self._apply_row(row, journal=False)
            self.applied_fill_id = max(self.applied_fill_id, fill_id)
            self.next_fill_id = max(self.next_fill_id, fill_id + 1)
            applied += 1
        return applied

    def _sync_fill_cursor(self) -> None:
        ids = [row.get("id") for row in _read_jsonl(self.paths.fills)]
        nums = [i for i in ids if isinstance(i, int)]
        if nums:
            self.next_fill_id = max(self.next_fill_id, max(nums) + 1)

    def _signal_due(self, now: datetime) -> bool:
        if self.last_signal is None:
            return True
        bars = self.cfg.rebalance.signal_interval_bars
        minutes = bars * self.cfg.forecast.bar_minutes
        return now - self.last_signal >= pd.Timedelta(minutes=minutes)

    def _ensure_gate(self, now: datetime) -> None:
        if self.gate is not None:
            return
        equity = self.mark_equity()
        if equity <= 0:
            equity = self.start_equity
        self.gate = RiskGate(self.cfg.risk, equity, now)

    def _mark_gate(self, marks: Mapping[str, float], now: datetime) -> None:
        self._ensure_gate(now)
        equity = self.mark_equity(marks)
        if self.gate is not None and equity > 0:
            self.gate.on_equity(equity, now)

    def _remember(self, marks: Mapping[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for ticker, price in marks.items():
            try:
                px = float(price)
            except (TypeError, ValueError):
                continue
            if px > 0 and math.isfinite(px):
                out[str(ticker)] = px
                lot = self.lots.get(str(ticker))
                if lot is not None:
                    lot.last_mark = px
        for lot in self.lots.values():
            out.setdefault(lot.ticker, lot.last_mark)
        return out

    def _qty(self, ticker: str) -> float:
        lot = self.lots.get(ticker)
        return 0.0 if lot is None else lot.qty

    def _accrue_funding(self, marks: Mapping[str, float], rates: Mapping[str, float], now: datetime) -> None:
        if self.last_cycle is None or not self.lots:
            return
        elapsed = (now - self.last_cycle).total_seconds() / 3600.0
        if elapsed <= 0:
            return
        elapsed = min(elapsed, 48.0)
        paid = 0.0
        for lot in self.lots.values():
            px = float(marks.get(lot.ticker) or lot.last_mark or 0.0)
            if px <= 0:
                continue
            raw = rates.get(lot.ticker, 0.0)
            try:
                window_rate = float(raw or 0.0)
            except (TypeError, ValueError):
                window_rate = 0.0
            per_hour = funding_per_bar_from_window(
                window_rate,
                60,
                window_hours=self.cfg.cost.funding_window_hours,
                cap=self.cfg.cost.funding_cap,
                deadband=self.cfg.cost.funding_deadband,
            )
            paid += lot.qty * px * per_hour * elapsed
        self.cash -= paid
        self.funding_paid += paid

    def _apply_stops(self, marks: Mapping[str, float], now: datetime) -> None:
        for ticker in list(self.book.symbols()):
            lot = self.lots.get(ticker)
            if lot is None:
                continue
            px = marks.get(ticker) or lot.last_mark
            if px is None or px <= 0:
                continue
            state = self.book.mark(ticker, round_price(float(px)), now)
            self._pull_dsl(ticker)
            if state.exit is ExitReason.NONE:
                continue
            reason = _EXIT_REASON.get(state.exit, "stop")
            self._fill_delta(ticker, -lot.qty, float(px), reason, now)

    def _flatten(self, marks: Mapping[str, float], now: datetime) -> None:
        for ticker in list(self.lots):
            lot = self.lots[ticker]
            px = marks.get(ticker) or lot.last_mark
            if px is None or px <= 0:
                continue
            self._fill_delta(ticker, -lot.qty, float(px), "rebalance", now)

    def _move_to(self, ticker: str, target: float, price: float, now: datetime) -> None:
        current = self._qty(ticker)
        target = round_qty(target)
        if abs(target - current) < 0.01:
            return
        if current != 0 and (target == 0 or (target > 0) != (current > 0)):
            self._fill_delta(ticker, -current, price, "rebalance", now)
            if abs(target) < 0.01:
                return
            self._open_if_allowed(ticker, target, price, now)
            return
        if current == 0:
            self._open_if_allowed(ticker, target, price, now)
            return
        self._fill_delta(ticker, target - current, price, "rebalance", now)

    def _open_if_allowed(self, ticker: str, target: float, price: float, now: datetime) -> None:
        if self.gate is None:
            self._ensure_gate(now)
        assert self.gate is not None
        if round_qty(abs(target)) <= 0:
            return
        if not self.gate.snapshot(now).entries_allowed:
            return
        try:
            self.gate.record_entry(now)
        except RiskGateError:
            return
        self._fill_delta(ticker, target, price, "rebalance", now)

    def _fill_delta(self, ticker: str, delta: float, price: float, reason: str, now: datetime) -> None:
        price = round_price(price)
        if price <= 0 or not math.isfinite(price):
            return
        current = self._qty(ticker)
        if current > 0 and delta < -current:
            delta = -current
        elif current < 0 and delta > -current:
            delta = -current
        qty = round_qty(abs(delta))
        if current != 0 and qty > abs(current) + 1e-9:
            qty = round_qty(abs(current))
        if qty <= 0:
            return
        side = "bid" if delta > 0 else "ask"
        self._ack(ticker, side, qty, price)
        self._apply_row(
            {
                "id": self.next_fill_id,
                "time": ensure_aware(now).isoformat(),
                "ticker": ticker,
                "side": side,
                "qty": qty,
                "price": price,
                "reason": reason,
            },
            journal=True,
        )

    def _ack(self, ticker: str, side: str, qty: float, price: float) -> None:
        lock_paper_client(self.client)
        order = self.client.place_order(
            PerpOrderRequest(
                ticker=ticker,
                side=side,
                count=qty,
                price=price,
                time_in_force="immediate_or_cancel",
            )
        )
        if order.dry_run is not True:
            raise RuntimeError("Fastcast paper received a live order acknowledgement")
        try:
            self.client.cancel_order(order.order_id)
        except Exception:
            return

    def _apply_row(self, row: Mapping[str, Any], *, journal: bool) -> None:
        ticker = str(row["ticker"])
        side = str(row["side"])
        qty = float(row["qty"])
        price = float(row["price"])
        reason = str(row.get("reason") or "rebalance")
        now = _parse_time(row.get("time")) or ensure_aware(self.clock())
        if side not in {"bid", "ask"} or qty <= 0 or price <= 0:
            return
        fee = price * qty * self.fee_rate
        signed = qty if side == "bid" else -qty
        if side == "bid":
            self.cash -= price * qty + fee
        else:
            self.cash += price * qty - fee
        self.fees_paid += fee
        realized, closed = self._position_after_fill(ticker, signed, qty, price, fee, now)
        stored = {
            "id": int(row["id"]) if isinstance(row.get("id"), int) else self.next_fill_id,
            "time": now.isoformat(),
            "ticker": ticker,
            "side": side,
            "qty": round(qty, 2),
            "price": price,
            "fee": fee,
            "reason": reason,
            "realized": realized,
            "closed": closed,
        }
        fill_id = int(stored["id"])
        if fill_id >= self.next_fill_id:
            self.next_fill_id = fill_id + 1
        self.applied_fill_id = max(self.applied_fill_id, fill_id)
        if closed and realized is not None and self.gate is not None:
            self.gate.record_close(float(realized), now)
        if journal:
            self._pending_rows.append(stored)

    def _position_after_fill(
        self,
        ticker: str,
        signed: float,
        qty: float,
        price: float,
        fee: float,
        now: datetime,
    ) -> tuple[float | None, bool]:
        lot = self.lots.get(ticker)
        if lot is None or abs(lot.qty) < 1e-12:
            self.lots[ticker] = Lot(
                ticker=ticker,
                qty=signed,
                entry=price,
                opened_at=now,
                open_fees=fee,
                stop_roe=self.cfg.dsl.hard_stop_roe,
                last_mark=price,
            )
            self._dsl_fresh(self.lots[ticker])
            return None, False
        same = (lot.qty > 0 and signed > 0) or (lot.qty < 0 and signed < 0)
        if same:
            new_qty = lot.qty + signed
            lot.entry = (abs(lot.qty) * lot.entry + qty * price) / abs(new_qty)
            lot.open_fees += fee
            lot.qty = new_qty
            lot.last_mark = price
            self._dsl_resize(lot)
            return None, False
        previous = abs(lot.qty)
        closing = min(qty, previous)
        frac = closing / previous
        entry_fee = lot.open_fees * frac
        exit_fee = price * closing * self.fee_rate
        sign = 1.0 if lot.qty > 0 else -1.0
        realized = sign * (price - lot.entry) * closing - entry_fee - exit_fee
        lot.open_fees -= entry_fee
        lot.qty = _signed_after_reduce(sign, previous, closing)
        lot.last_mark = price
        if abs(lot.qty) < 0.005:
            self.lots.pop(ticker, None)
            if ticker in self.book._positions:
                self.book.close(ticker)
            return realized, True
        self._dsl_resize(lot)
        return realized, False

    def _refresh_signal(self, cycle: CycleInput, marks: Mapping[str, float], now: datetime) -> dict[str, float]:
        closes = cycle.closes
        assert closes is not None
        symbols = [s for s in closes.columns if s in self.cfg.symbols() or str(s) in self.cfg.symbols()]
        frame = closes.loc[:, symbols] if symbols else closes.iloc[:, 0:0]
        if frame.empty:
            self.chronos_note = self.chronos_note or "skipped: no closes"
            return {}
        self._score_pending(frame)
        chronos_mu, note = self._chronos_mu(frame)
        self.chronos_note = note
        hold = self.cfg.rebalance.signal_interval_bars
        mom = lookback_expected_return(frame, self.cfg.ensemble.momentum_lookback_bars, hold, sign=1.0)
        rev = lookback_expected_return(frame, self.cfg.ensemble.reversal_lookback_bars, hold, sign=-1.0)
        legs: dict[str, dict[str, float]] = {
            "momentum": _series_map(mom),
            "reversal": _series_map(rev),
        }
        if chronos_mu is not None:
            legs["chronos"] = _series_map(chronos_mu.reindex(frame.columns))
        last = frame.iloc[-1]
        self.pending = {
            "time": now.isoformat(),
            "prices": _series_map(last),
            "legs": legs,
        }
        mu = build_signal(frame, self.cfg, self.health, chronos_mu=chronos_mu)
        return self._targets_from_signal(frame, mu, marks, cycle.volume_usd, cycle.funding_rate, now)

    def _score_pending(self, closes: pd.DataFrame) -> None:
        pending = self.pending
        if not pending or pending.get("scored"):
            return
        pending["scored"] = True
        prices = pending.get("prices") or {}
        realized: dict[str, float] = {}
        for ticker, then_px in prices.items():
            if ticker not in closes.columns:
                continue
            try:
                now_px = float(closes[ticker].iloc[-1])
                prev = float(then_px)
            except (TypeError, ValueError):
                continue
            if prev > 0 and now_px > 0:
                realized[str(ticker)] = math.log(now_px / prev)
        legs = pending.get("legs") or {}
        for leg, preds in legs.items():
            if not isinstance(preds, dict):
                continue
            names = [n for n in preds if n in realized and _finite(preds[n])]
            if not names:
                continue
            predicted = sum(float(preds[n]) for n in names) / len(names)
            actual = sum(realized[n] for n in names) / len(names)
            if not _finite(predicted) or not _finite(actual):
                continue
            self.health.record(str(leg), predicted, actual)

    def _chronos_mu(self, closes: pd.DataFrame) -> tuple[pd.Series | None, str]:
        pipeline = self.chronos_pipeline
        if pipeline is None and not _chronos_installed():
            return None, "skipped: chronos is not installed"
        if pipeline is None and os.environ.get("VOLCAST_FASTCAST_CHRONOS", "1") == "0":
            return None, "skipped: VOLCAST_FASTCAST_CHRONOS=0"
        if pipeline is None:
            pipeline = _try_load_chronos(self.cfg)
            if pipeline is None:
                return None, "skipped: chronos pipeline did not load"
        try:
            panels: list[SymbolBars] = []
            for symbol in closes.columns:
                px = pd.to_numeric(closes[symbol], errors="coerce").dropna()
                px = px[px > 0]
                if len(px) < 8:
                    continue
                bars = pd.DataFrame(
                    {"open": px, "high": px, "low": px, "close": px, "volume": 0.0},
                    index=pd.to_datetime(px.index, unit="s", utc=True)
                    if _epoch_index(px.index)
                    else px.index,
                )
                panels.append(SymbolBars(symbol=str(symbol), venue=self.cfg.venue_of(str(symbol)), bars=bars))
            if not panels:
                return None, "skipped: not enough bars for chronos"
            forecasts = forecast_closes(panels, self.cfg, pipeline)
            series = pd.Series({row.symbol: row.mu for row in forecasts}, dtype=float)
            return series, "chronos scored"
        except Exception as exc:
            return None, f"skipped: {type(exc).__name__}"

    def _targets_from_signal(
        self,
        closes: pd.DataFrame,
        mu: pd.Series,
        marks: Mapping[str, float],
        volume_usd: Mapping[str, float],
        funding_rate: Mapping[str, float],
        now: datetime,
    ) -> dict[str, float]:
        symbols = [str(s) for s in closes.columns]
        self._ensure_gate(now)
        assert self.gate is not None
        last = pd.to_numeric(closes.iloc[-1], errors="coerce")
        logret = np.log(closes.where(closes.gt(0))).diff()
        sigma_bar = logret.rolling(self.cfg.forecast.vol_window, min_periods=3).std().iloc[-1]
        sigma_h = pd.to_numeric(sigma_bar, errors="coerce") * math.sqrt(self.cfg.forecast.horizon_bars)
        ema_last = {}
        for symbol in symbols:
            series = pd.to_numeric(closes[symbol], errors="coerce").dropna()
            try:
                ema_last[symbol] = float(ema(series, self.cfg.trend.ema_span).iloc[-1])
            except (ValueError, IndexError):
                ema_last[symbol] = float("nan")
        mark_s = pd.Series(
            {s: float(marks.get(s) or last.get(s) or 0.0) for s in symbols},
            dtype=float,
        )
        equity = self.mark_equity(marks)
        inventory = {}
        for symbol in symbols:
            px = float(mark_s.get(symbol) or 0.0)
            qty = self._qty(symbol)
            inventory[symbol] = (qty * px / equity) if equity > 0 and px > 0 else 0.0
        funding = {}
        for symbol in symbols:
            raw = funding_rate.get(symbol, 0.0)
            try:
                window_rate = float(raw or 0.0)
            except (TypeError, ValueError):
                window_rate = 0.0
            funding[symbol] = funding_per_bar_from_window(
                window_rate,
                self.cfg.forecast.bar_minutes,
                window_hours=self.cfg.cost.funding_window_hours,
                cap=self.cfg.cost.funding_cap,
                deadband=self.cfg.cost.funding_deadband,
            )
        state = MarketState(
            mu=pd.to_numeric(mu.reindex(symbols), errors="coerce").fillna(0.0),
            sigma_h=pd.to_numeric(sigma_h.reindex(symbols), errors="coerce"),
            close=pd.to_numeric(last.reindex(symbols), errors="coerce"),
            ema=pd.Series(ema_last, dtype=float),
            mark=mark_s,
            signal_price=pd.to_numeric(last.reindex(symbols), errors="coerce"),
            funding_per_bar=pd.Series(funding, dtype=float),
            inventory=pd.Series(inventory, dtype=float),
            current_weight=pd.Series(inventory, dtype=float),
        )
        volume = pd.Series({s: volume_usd.get(s, float("nan")) for s in symbols}, dtype=float)
        corr = logret.corr()
        plan = plan_targets(
            state,
            self.cfg,
            self.gate.snapshot(now),
            correlation=corr,
            volume_usd=volume,
        )
        return {str(k): float(v) for k, v in plan.weights.items() if _finite(v)}

    def _save_snapshot(self, now: datetime) -> None:
        marks = {lot.ticker: lot.last_mark for lot in self.lots.values() if lot.last_mark > 0}
        snapshot = self._public_positions(marks, now)
        snapshot["state"] = self._state()
        _write_json(self.paths.positions, snapshot)

    def _write_cycle(self, marks: Mapping[str, float], now: datetime) -> None:
        self.paths.root.mkdir(parents=True, exist_ok=True)
        seen = {row.get("id") for row in _read_jsonl(self.paths.fills)}
        for row in self._pending_rows:
            if row.get("id") in seen:
                continue
            _append_jsonl(self.paths.fills, row)
            seen.add(row.get("id"))
        self._pending_rows.clear()
        equity = self.mark_equity(marks)
        if equity > self.equity_peak:
            self.equity_peak = equity
        _append_jsonl(
            self.paths.equity,
            {
                "time": now.isoformat(),
                "equity": equity,
                "gross": self._gross(marks),
                "net": equity - self.start_equity,
                "drawdown": max(0.0, self.equity_peak - equity),
                "funding_paid": self.funding_paid,
            },
        )
        health = self._health_row(now)
        health["state"] = self._state()
        _append_jsonl(self.paths.health, health)
        snapshot = self._public_positions(marks, now)
        snapshot["state"] = self._state()
        _write_json(self.paths.positions, snapshot)

    def _gross(self, marks: Mapping[str, float]) -> float:
        total = 0.0
        for lot in self.lots.values():
            px = float(marks.get(lot.ticker) or lot.last_mark or 0.0)
            if px > 0:
                total += abs(lot.qty) * px
        return total

    def _public_positions(self, marks: Mapping[str, float], now: datetime) -> dict[str, Any]:
        rows = []
        for lot in self.lots.values():
            px = float(marks.get(lot.ticker) or lot.last_mark or 0.0)
            roe = 0.0
            if lot.entry > 0 and px > 0:
                sign = 1.0 if lot.qty > 0 else -1.0
                roe = sign * (px / lot.entry - 1.0) * self.cfg.dsl.leverage
            rows.append(
                {
                    "ticker": lot.ticker,
                    "side": lot.side,
                    "qty": round(abs(lot.qty), 2),
                    "entry": lot.entry,
                    "mark": px,
                    "roe": roe,
                    "stop_roe": lot.stop_roe,
                    "peak_roe": lot.peak_roe,
                    "phase": lot.phase,
                    "opened_at": lot.opened_at.isoformat(),
                    "notional": abs(lot.qty) * px if px > 0 else 0.0,
                }
            )
        rows.sort(key=lambda row: row["ticker"])
        return {
            "time": now.isoformat(),
            "paper": True,
            "equity": self.mark_equity(marks),
            "start_equity": self.start_equity,
            "cash": self.cash,
            "gross": self._gross(marks),
            "funding_paid": self.funding_paid,
            "fees_paid": self.fees_paid,
            "positions": rows,
        }

    def _health_row(self, now: datetime) -> dict[str, Any]:
        legs = []
        for name in _LEGS:
            status = self.health.status(name)
            legs.append(
                {
                    "leg": status.leg,
                    "on": status.weight > 0,
                    "hit_rate": status.hit_rate,
                    "scored_holds": status.observations,
                    "weight": status.weight,
                    "reason": status.reason,
                    "signed_return": status.signed_return,
                    "rmse": status.rmse,
                }
            )
        snap = self.gate.snapshot(now) if self.gate is not None else None
        return {
            "time": now.isoformat(),
            "paper": True,
            "min_observations": self.cfg.ensemble.health_min_observations,
            "legs": legs,
            "risk_gate": None
            if snap is None
            else {
                "status": snap.status.value,
                "entries_allowed": snap.entries_allowed,
                "reason": snap.reason,
                "drawdown": snap.drawdown,
                "consecutive_losses": snap.consecutive_losses,
                "entries_today": snap.entries_today,
                "day_pnl": snap.day_pnl,
                "equity": snap.equity,
            },
            "chronos": self.chronos_note,
            "flat_reason": _flat_reason(legs, len(self.lots), self.cfg.ensemble.health_min_observations),
            "positions": len(self.lots),
        }

    def _state(self) -> dict[str, Any]:
        gate = None
        if self.gate is not None:
            gate = {
                "equity": self.gate._equity,
                "peak_equity": self.gate._peak,
                "day_start_equity": self.gate._day_start,
                "day": self.gate._day.isoformat(),
                "entries_today": self.gate._entries,
                "consecutive_losses": self.gate._consec,
                "daily_halted": self.gate._daily_halted,
                "drawdown_latched": self.gate._drawdown_latched,
                "cooldown_until": self.gate._cooldown_until.isoformat() if self.gate._cooldown_until else None,
            }
        observations = {
            leg: [[p, r] for p, r in self.health._obs.get(leg, ())]
            for leg in _LEGS
        }
        return {
            "start_equity": self.start_equity,
            "cash": self.cash,
            "equity_peak": self.equity_peak,
            "funding_paid": self.funding_paid,
            "fees_paid": self.fees_paid,
            "applied_fill_id": self.applied_fill_id,
            "next_fill_id": self.next_fill_id,
            "last_signal": self.last_signal.isoformat() if self.last_signal else None,
            "last_cycle": self.last_cycle.isoformat() if self.last_cycle else None,
            "pending": self.pending,
            "chronos_note": self.chronos_note,
            "lots": [_lot_row(lot) for lot in self.lots.values()],
            "health_observations": observations,
            "gate": gate,
        }

    def _dsl_fresh(self, lot: Lot) -> None:
        if lot.ticker in self.book._positions:
            self.book.close(lot.ticker)
        side = Side.LONG if lot.qty > 0 else Side.SHORT
        self.book.open(lot.ticker, side, lot.entry, abs(lot.qty), lot.opened_at)
        self._dsl_copy_back(lot)

    def _dsl_copy_back(self, lot: Lot) -> None:
        state = self.book._positions.get(lot.ticker)
        if state is None:
            return
        self.book._positions[lot.ticker] = _replaced_state(state, lot)

    def _dsl_resize(self, lot: Lot) -> None:
        if lot.ticker not in self.book._positions:
            self._dsl_fresh(lot)
            return
        self._dsl_copy_back(lot)

    def _pull_dsl(self, ticker: str) -> None:
        state = self.book._positions.get(ticker)
        lot = self.lots.get(ticker)
        if state is None or lot is None:
            return
        lot.peak_roe = state.peak_roe
        lot.phase = state.phase.value
        lot.stop_roe = state.stop_roe
        lot.locked_roe = state.locked_roe
        lot.tier = state.tier
        lot.last_roe = state.last_roe


def fetch_cycle(
    data: KalshiPerpData,
    cfg: FastcastConfig,
    now: datetime,
    *,
    need_closes: bool,
) -> CycleInput:
    """Public marks, and hourly closes when the signal is due. No orders."""
    symbols = cfg.symbols()
    markets = data.list_markets(status="active", tickers=symbols)
    by_ticker = {market.ticker: market for market in markets}
    marks: dict[str, float] = {}
    volume: dict[str, float] = {}
    for ticker in symbols:
        market = by_ticker.get(ticker)
        if market is None:
            continue
        px = mark_price(market)
        if px is not None:
            marks[ticker] = px
        if market.volume_24h_notional is not None:
            volume[ticker] = float(market.volume_24h_notional)
    funding: dict[str, float] = {}
    for ticker in symbols:
        try:
            estimate = data.funding_estimate(ticker)
        except Exception:
            continue
        if estimate.funding_rate is not None:
            funding[ticker] = float(estimate.funding_rate)
    closes = None
    if need_closes:
        closes = _fetch_closes(data, symbols, now, _history_bars(cfg))
    return CycleInput(now=now, marks=marks, closes=closes, volume_usd=volume, funding_rate=funding)


def _history_bars(cfg: FastcastConfig) -> int:
    bars = max(
        cfg.ensemble.momentum_lookback_bars,
        cfg.ensemble.reversal_lookback_bars,
        cfg.trend.ema_span,
        cfg.forecast.vol_window,
    ) + 8
    if _chronos_installed() and os.environ.get("VOLCAST_FASTCAST_CHRONOS", "1") != "0":
        bars = max(bars, cfg.forecast.context_len)
    return bars


def _fetch_closes(data: KalshiPerpData, symbols: tuple[str, ...], now: datetime, bars: int) -> pd.DataFrame:
    end = int(now.timestamp())
    # Hourly candles. The profile's bar is 60 minutes; Kalshi has no 15-minute perp candle.
    start = end - (bars + 4) * 3600
    columns: dict[str, pd.Series] = {}
    for ticker in symbols:
        try:
            candles = data.candlesticks(ticker, start_ts=start, end_ts=end, period_interval=60)
        except Exception:
            continue
        if not candles:
            continue
        columns[ticker] = pd.Series({candle.end_ts: candle.close for candle in candles}, dtype=float).sort_index()
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns).sort_index()


def _flat_reason(legs: list[dict[str, Any]], positions: int, minimum: int) -> str | None:
    if positions:
        return None
    if any(leg.get("on") for leg in legs):
        return (
            "No position is open. A leg can be on while the cost filter, the volume floor, "
            "or the risk gate still keeps the book flat."
        )
    scored = [int(leg.get("scored_holds") or 0) for leg in legs]
    if not legs or all(n < minimum for n in scored):
        return (
            f"The book is flat because every leg is still warming up. "
            f"A leg stays off until it has {minimum} scored holds. "
            f"Those holds are scored from prices, so the runner does not trade just to fill the window."
        )
    detail = ", ".join(f"{leg['leg']} is off ({leg['reason']})" for leg in legs)
    return f"The book is flat. {detail}."


def _new_health(cfg: FastcastConfig) -> ForecastHealth:
    ens = cfg.ensemble
    return ForecastHealth(
        window=ens.health_window,
        min_observations=ens.health_min_observations,
        min_hit_rate=ens.health_min_hit_rate,
        blowout_multiple=ens.health_blowout_multiple,
    )


def _restore_gate(cfg: FastcastConfig, blob: Mapping[str, Any]) -> RiskGate:
    equity = float(blob.get("equity") or 0.0)
    if equity <= 0:
        equity = 1.0
    day = _parse_day(blob.get("day")) or datetime.now(timezone.utc).date()
    anchor = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    gate = RiskGate(cfg.risk, equity, anchor)
    gate._peak = float(blob.get("peak_equity", equity))
    gate._day_start = float(blob.get("day_start_equity", equity))
    gate._day = day
    gate._entries = int(blob.get("entries_today", 0))
    gate._consec = int(blob.get("consecutive_losses", 0))
    gate._daily_halted = bool(blob.get("daily_halted", False))
    gate._drawdown_latched = bool(blob.get("drawdown_latched", False))
    gate._equity = equity
    gate._cooldown_until = _parse_time(blob.get("cooldown_until"))
    return gate


def _lot_row(lot: Lot) -> dict[str, Any]:
    return {
        "ticker": lot.ticker,
        "qty": lot.qty,
        "entry": lot.entry,
        "opened_at": lot.opened_at.isoformat(),
        "open_fees": lot.open_fees,
        "peak_roe": lot.peak_roe,
        "phase": lot.phase,
        "stop_roe": lot.stop_roe,
        "locked_roe": lot.locked_roe,
        "tier": lot.tier,
        "last_roe": lot.last_roe,
        "last_mark": lot.last_mark,
    }


def _lot_from_row(row: Mapping[str, Any]) -> Lot | None:
    opened = _parse_time(row.get("opened_at"))
    if opened is None or not row.get("ticker"):
        return None
    try:
        qty = float(row["qty"])
        entry = float(row["entry"])
    except (KeyError, TypeError, ValueError):
        return None
    return Lot(
        ticker=str(row["ticker"]),
        qty=qty,
        entry=entry,
        opened_at=opened,
        open_fees=float(row.get("open_fees") or 0.0),
        peak_roe=float(row.get("peak_roe") or 0.0),
        phase=str(row.get("phase") or "phase1"),
        stop_roe=float(row.get("stop_roe") if row.get("stop_roe") is not None else -0.15),
        locked_roe=float(row.get("locked_roe") or 0.0),
        tier=row.get("tier") if isinstance(row.get("tier"), int) else None,
        last_roe=float(row.get("last_roe") or 0.0),
        last_mark=float(row.get("last_mark") or 0.0),
    )


def _replaced_state(state: Any, lot: Lot) -> Any:
    from dataclasses import replace

    side = Side.LONG if lot.qty > 0 else Side.SHORT
    phase = DslPhase(lot.phase) if lot.phase in {p.value for p in DslPhase} else state.phase
    return replace(
        state,
        side=side,
        entry_price=lot.entry,
        qty=abs(lot.qty),
        opened_at=lot.opened_at,
        peak_roe=lot.peak_roe,
        phase=phase,
        exit=ExitReason.NONE,
        stop_roe=lot.stop_roe,
        locked_roe=lot.locked_roe,
        tier=lot.tier,
        last_roe=lot.last_roe,
    )


def _signed_after_reduce(sign: float, previous_abs: float, closing: float) -> float:
    leftover = previous_abs - closing
    if leftover <= 1e-9:
        return 0.0
    return sign * leftover


def _series_map(series: pd.Series) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in series.items():
        if _finite(value):
            out[str(key)] = float(value)
    return out


def _finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def _epoch_index(index: pd.Index) -> bool:
    if len(index) == 0:
        return False
    sample = index[0]
    return isinstance(sample, (int, float, np.integer, np.floating)) and not isinstance(sample, bool)


def _chronos_installed() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("chronos") is not None
    except Exception:
        return False


def _try_load_chronos(cfg: FastcastConfig) -> object | None:
    try:
        from chronos import Chronos3Pipeline
    except Exception:
        return None
    try:
        return Chronos3Pipeline.from_pretrained(cfg.forecast.model_id, device_map="cpu")
    except Exception:
        return None


def _load_cfg(config_path: Path | None) -> FastcastConfig:
    path = config_path if config_path is not None else _default_config_path()
    if path is None:
        return FastcastConfig()
    return load_fastcast_config(path)


def _default_config_path() -> Path | None:
    cwd = Path("configs") / "fastcast.toml"
    packaged = Path(__file__).resolve().parents[2] / "configs" / "fastcast.toml"
    if cwd.is_file():
        return cwd
    if packaged.is_file():
        return packaged
    return None


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_day(value: Any) -> date | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _newer_book_state(snapshot: dict[str, Any] | None, health: dict[str, Any] | None) -> dict[str, Any] | None:
    """Pick the resume blob. A health line written after a stale snapshot wins."""
    snap_state = snapshot.get("state") if isinstance(snapshot, dict) else None
    health_state = health.get("state") if isinstance(health, dict) else None
    snap_state = snap_state if isinstance(snap_state, dict) else None
    health_state = health_state if isinstance(health_state, dict) else None
    if snap_state is None:
        return health_state
    if health_state is None or not isinstance(health, dict) or not isinstance(snapshot, dict):
        return snap_state
    health_time = _parse_time(health.get("time"))
    snap_time = _parse_time(snapshot.get("time"))
    if health_time is not None and snap_time is not None and health_time > snap_time:
        return health_state
    return snap_state


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_jsonable(row), allow_nan=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _write_json(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_jsonable(row), allow_nan=False, indent=2)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Fastcast crypto book in paper mode. Never places a live order."
    )
    parser.add_argument("--once", action="store_true", help="run a single 15-minute check and exit")
    parser.add_argument("--data-dir", type=Path, default=None, help="defaults to FASTTRADE_OUT")
    parser.add_argument("--equity", type=float, default=1000.0, help="starting paper equity when there is no snapshot")
    parser.add_argument("--config", type=Path, default=None, help="defaults to configs/fastcast.toml")
    args = parser.parse_args(argv)
    session = PaperSession(data_dir=args.data_dir, equity=args.equity, config_path=args.config)
    print(
        f"Fastcast paper. dry_run=True allow_live=False. files={session.paths.root}",
        flush=True,
    )
    print("Public marks only. Fills are simulated at the mark plus the taker fee.", flush=True)
    while True:
        started = time.monotonic()
        try:
            session.run_once()
            print(session.status_line(), flush=True)
        except KeyboardInterrupt:
            print("stopped", flush=True)
            return 0
        except Exception as exc:
            print(f"cycle failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if args.once:
            return 0
        wait = session.cfg.rebalance.interval_minutes * 60 - (time.monotonic() - started)
        if wait > 0:
            try:
                time.sleep(wait)
            except KeyboardInterrupt:
                print("stopped", flush=True)
                return 0


if __name__ == "__main__":
    sys.exit(main())
