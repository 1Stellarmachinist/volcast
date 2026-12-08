"""Paper fills, restart, and the Fastcast research endpoints."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from volcast.api.main import create_app
from volcast.fastcast import paper as paper_mod
from volcast.fastcast.config import EnsembleConfig, FastcastConfig, RebalanceConfig
from volcast.fastcast.paper import (
    FILLS_NAME,
    CycleInput,
    PaperSession,
    lock_paper_client,
    make_paper_client,
)
from volcast.fastcast.risk import RiskLimits
from volcast.kalshi_perp import FundingEstimate, PerpCandle, PerpMarket, PerpOrderRequest, PricePoint

T0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
BTC = "KXBTCPERP"
ETH = "KXETHPERP"


def _session(tmp_path: Path, **kwargs) -> PaperSession:
    cfg = kwargs.pop("cfg", FastcastConfig())
    return PaperSession(data_dir=tmp_path, equity=1000, cfg=cfg, **kwargs)


def _marks(price: float, ticker: str = BTC) -> dict[str, float]:
    return {ticker: price}


def test_the_order_client_cannot_leave_paper_mode():
    source = Path(paper_mod.__file__).read_text(encoding="utf-8")
    assert "dry_run=False" not in source
    assert "allow_live=True" not in source
    client = make_paper_client(1000)
    assert client.dry_run is True
    assert client.allow_live is False
    with pytest.raises(RuntimeError, match="refuses"):
        client._transport.send("POST", "https://kalshi.example/orders", {}, None, 1.0)
    order = client.place_order(
        PerpOrderRequest(ticker=BTC, side="bid", count=1, price=1, time_in_force="immediate_or_cancel")
    )
    assert order.dry_run is True
    client.allow_live = True
    with pytest.raises(RuntimeError, match="live client"):
        lock_paper_client(client)


def test_fills_charge_the_taker_fee_at_the_mark(tmp_path: Path):
    session = _session(tmp_path)
    assert session.fee_rate == pytest.approx(0.0012)
    session.simulate_fill(BTC, "bid", 10, 10, "rebalance", T0)
    opened = session._pending_rows[-1]
    assert opened["side"] == "bid"
    assert opened["price"] == pytest.approx(10)
    assert opened["qty"] == pytest.approx(10)
    assert opened["fee"] == pytest.approx(10 * 10 * 0.0012)
    assert opened["reason"] == "rebalance"
    assert opened["realized"] is None
    assert session.cash == pytest.approx(1000 - 100 - 0.12)
    assert session.mark_equity(_marks(10)) == pytest.approx(999.88)

    session.simulate_fill(BTC, "ask", 4, 12, "rebalance", T0)
    reduced = session._pending_rows[-1]
    assert reduced["fee"] == pytest.approx(4 * 12 * 0.0012)
    assert reduced["closed"] is False
    assert reduced["realized"] == pytest.approx((12 - 10) * 4 - 0.12 * 0.4 - reduced["fee"])
    assert session._qty(BTC) == pytest.approx(6)
    assert session.mark_equity(_marks(12)) == pytest.approx(1019.8224)

    session.simulate_fill(BTC, "ask", 6, 12, "rebalance", T0)
    closed = session._pending_rows[-1]
    assert closed["closed"] is True
    assert closed["realized"] == pytest.approx(11.8416)
    assert session.lots == {}
    assert session.cash == pytest.approx(1019.736)
    assert session.fees_paid == pytest.approx(0.264)


def test_a_short_open_pays_the_same_fee(tmp_path: Path):
    session = _session(tmp_path)
    session.simulate_fill(BTC, "ask", 10, 10, "rebalance", T0)
    assert session.lots[BTC].qty == pytest.approx(-10)
    assert session.cash == pytest.approx(1000 + 100 - 0.12)
    assert session.mark_equity(_marks(10)) == pytest.approx(999.88)


def test_stop_ratchet_and_timeout_close_at_the_mark(tmp_path: Path):
    stopped = _session(tmp_path)
    stopped.simulate_fill(BTC, "bid", 10, 10, "rebalance", T0)
    stopped.run_cycle(CycleInput(now=T0 + timedelta(minutes=15), marks=_marks(8.4)))
    assert stopped.lots == {}
    reasons = [row["reason"] for row in _read(tmp_path / FILLS_NAME)]
    assert reasons == ["rebalance", "stop"]
    exit_fill = _read(tmp_path / FILLS_NAME)[-1]
    assert exit_fill["price"] == pytest.approx(8.4)
    assert exit_fill["fee"] == pytest.approx(10 * 8.4 * 0.0012)
    assert exit_fill["realized"] == pytest.approx(-16.2208)
    assert stopped.cash == pytest.approx(983.7792)

    armed = _session(tmp_path / "ratchet")
    armed.simulate_fill(BTC, "bid", 10, 10, "rebalance", T0)
    armed.run_cycle(CycleInput(now=T0 + timedelta(minutes=15), marks=_marks(11)))
    assert armed.lots[BTC].phase == "phase2"
    assert armed.lots[BTC].peak_roe == pytest.approx(0.10)
    resumed = PaperSession(data_dir=tmp_path / "ratchet", equity=1000, cfg=FastcastConfig())
    assert resumed.lots[BTC].peak_roe == pytest.approx(0.10)
    resumed.run_cycle(CycleInput(now=T0 + timedelta(minutes=30), marks=_marks(10.2)))
    assert resumed.lots == {}
    assert _read(tmp_path / "ratchet" / FILLS_NAME)[-1]["reason"] == "ratchet"

    timed = _session(tmp_path / "timeout")
    timed.simulate_fill(BTC, "bid", 10, 10, "rebalance", T0)
    timed.run_cycle(CycleInput(now=T0 + timedelta(days=8), marks=_marks(10)))
    assert timed.lots == {}
    assert _read(tmp_path / "timeout" / FILLS_NAME)[-1]["reason"] == "timeout"


def test_funding_is_charged_to_longs_between_checks(tmp_path: Path):
    session = _session(tmp_path)
    session.simulate_fill(BTC, "bid", 10, 10, "rebalance", T0)
    session.run_cycle(CycleInput(now=T0, marks=_marks(10)))
    cash = session.cash
    session.run_cycle(
        CycleInput(
            now=T0 + timedelta(hours=8),
            marks=_marks(10),
            funding_rate={BTC: 0.008},
        )
    )
    assert session.funding_paid == pytest.approx(0.8)
    assert session.cash == pytest.approx(cash - 0.8)
    assert session.lots[BTC].qty == pytest.approx(10)


def test_restart_resumes_the_book_and_replays_a_fill_once(tmp_path: Path):
    session = _session(tmp_path)
    session.simulate_fill(BTC, "bid", 10, 10, "rebalance", T0)
    session.run_cycle(CycleInput(now=T0, marks=_marks(10)))
    assert len(_read(tmp_path / FILLS_NAME)) == 1
    cash = session.cash

    again = PaperSession(data_dir=tmp_path, equity=99999, cfg=FastcastConfig())
    assert again.cash == pytest.approx(cash)
    assert again.start_equity == pytest.approx(1000)
    assert again.lots[BTC].qty == pytest.approx(10)
    assert len(_read(tmp_path / FILLS_NAME)) == 1

    extra = {
        "id": 2,
        "time": (T0 + timedelta(minutes=15)).isoformat(),
        "ticker": BTC,
        "side": "ask",
        "qty": 10,
        "price": 12,
        "reason": "rebalance",
    }
    with (tmp_path / FILLS_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(extra) + "\n")
    repaired = PaperSession(data_dir=tmp_path, equity=1000, cfg=FastcastConfig())
    assert repaired.lots == {}
    assert repaired.cash == pytest.approx(1019.736)
    assert len(_read(tmp_path / FILLS_NAME)) == 2
    second = PaperSession(data_dir=tmp_path, equity=1000, cfg=FastcastConfig())
    assert second.cash == pytest.approx(repaired.cash)
    assert len(_read(tmp_path / FILLS_NAME)) == 2


def test_the_book_stays_flat_while_legs_warm_up_and_the_score_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_mod, "_chronos_installed", lambda: False)
    cfg = FastcastConfig(
        ensemble=EnsembleConfig(
            momentum_lookback_bars=4,
            reversal_lookback_bars=3,
            health_window=14,
            health_min_observations=14,
            health_min_hit_rate=0.5,
            health_blowout_multiple=3.0,
        ),
        rebalance=RebalanceConfig(interval_minutes=15, signal_interval_bars=1),
    )
    session = _session(tmp_path, cfg=cfg)
    marks = {BTC: 10.7, ETH: 5.35}
    session.run_cycle(CycleInput(now=T0, marks=marks, closes=_closes(), volume_usd=_volume()))
    assert session.lots == {}
    assert _read(tmp_path / FILLS_NAME) == []
    assert session.health.status("momentum").observations == 0
    assert "warming" in (session._health_row(T0)["flat_reason"] or "")
    assert "not installed" in session.chronos_note

    session.run_cycle(
        CycleInput(
            now=T0 + timedelta(hours=2),
            marks={BTC: 11.2, ETH: 5.6},
            closes=_closes(bump=0.5),
            volume_usd=_volume(),
        )
    )
    assert session.health.status("momentum").observations == 1
    assert session.health.weight("momentum") == 0.0
    assert session.lots == {}

    resumed = PaperSession(data_dir=tmp_path, equity=1000, cfg=cfg)
    assert resumed.health.status("momentum").observations == 1
    assert resumed.health.status("reversal").observations == 1
    resumed.run_cycle(
        CycleInput(
            now=T0 + timedelta(hours=4),
            marks={BTC: 11.5, ETH: 5.8},
            closes=_closes(bump=0.8),
            volume_usd=_volume(),
        )
    )
    assert resumed.health.status("momentum").observations == 2
    assert resumed.lots == {}


def test_a_public_cycle_does_not_call_the_order_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_mod, "_chronos_installed", lambda: False)
    fake = _FakeData()
    session = PaperSession(data_dir=tmp_path, equity=1000, cfg=FastcastConfig(), data=fake, clock=lambda: T0)
    session.run_once()
    assert session.client.dry_run is True
    assert session.client.allow_live is False
    assert session.client._perp_seq == 0
    assert fake.markets and fake.candles and fake.funding
    assert (tmp_path / "fastcast-equity.jsonl").is_file()
    assert (tmp_path / "fastcast-health.jsonl").is_file()
    assert (tmp_path / "fastcast-positions.json").is_file()
    assert session.lots == {}


def test_entry_cap_blocks_the_second_new_name(tmp_path: Path):
    cfg = FastcastConfig(risk=RiskLimits(max_entries_per_day=1, max_consecutive_losses=5))
    session = _session(tmp_path, cfg=cfg)
    session.trade_toward({BTC: 0.1, ETH: 0.1}, {BTC: 10.0, ETH: 10.0}, T0)
    assert set(session.lots) == {BTC}
    assert session.gate is not None
    assert session.gate.snapshot(T0).entries_today == 1
    assert session.gate.snapshot(T0).entries_allowed is False


def test_fastcast_endpoints_and_the_old_paper_route(tmp_path, monkeypatch):
    monkeypatch.setattr("volcast.api.routes_research.FASTTRADE_OUT", tmp_path)
    client = TestClient(create_app())
    empty = client.get("/api/research/fastcast/summary")
    assert empty.status_code == 200
    body = empty.json()
    assert body["empty"] is True
    assert body["stale"] is False
    assert body["paper"] is True
    assert client.get("/api/research/fastcast/positions").json()["positions"] == []
    assert client.get("/api/research/fastcast/fills").json()["rows"] == []
    assert client.get("/api/research/fastcast/equity").json()["points"] == []
    health = client.get("/api/research/fastcast/health").json()
    assert health["legs"] == []
    assert "14 scored holds" in health["flat_reason"]
    assert client.get("/api/research/paper").json()["equity_samples"] == 0

    now = datetime.now(timezone.utc)
    _write_jsonl(
        tmp_path / "fastcast-fills.jsonl",
        [
            {"id": 1, "time": (now - timedelta(minutes=20)).isoformat(), "ticker": BTC, "side": "bid",
             "qty": 1, "price": 4, "fee": 0.0048, "reason": "rebalance", "realized": None, "closed": False},
            {"id": 2, "time": (now - timedelta(minutes=10)).isoformat(), "ticker": BTC, "side": "ask",
             "qty": 1, "price": 5, "fee": 0.006, "reason": "stop", "realized": 0.8, "closed": True},
            {"id": 3, "time": now.isoformat(), "ticker": ETH, "side": "bid", "qty": 2, "price": 3,
             "fee": 0.0072, "reason": "rebalance", "realized": None, "closed": False},
        ],
    )
    _write_jsonl(
        tmp_path / "fastcast-equity.jsonl",
        [
            {"time": (now - timedelta(minutes=20)).isoformat(), "equity": 1000, "gross": 0, "net": 0,
             "drawdown": 0, "funding_paid": 0},
            {"time": (now - timedelta(minutes=10)).isoformat(), "equity": 990, "gross": 4, "net": -10,
             "drawdown": 10, "funding_paid": 0.1},
            {"time": now.isoformat(), "equity": 1004, "gross": 6, "net": 4, "drawdown": 0,
             "funding_paid": 0.25},
        ],
    )
    (tmp_path / "fastcast-positions.json").write_text(
        json.dumps({
            "time": now.isoformat(),
            "equity": 1004,
            "start_equity": 1000,
            "gross": 6,
            "funding_paid": 0.25,
            "positions": [{"ticker": ETH, "side": "long", "qty": 2, "roe": 0.01, "stop_roe": -0.15}],
            "state": {"cash": 1},
        }),
        encoding="utf-8",
    )
    _write_jsonl(
        tmp_path / "fastcast-health.jsonl",
        [{
            "time": now.isoformat(),
            "min_observations": 14,
            "legs": [{"leg": "momentum", "on": False, "hit_rate": None, "scored_holds": 2,
                      "reason": "warming up"}],
            "risk_gate": {"status": "open", "reason": "entries allowed"},
            "flat_reason": "The book is flat because every leg is still warming up.",
            "chronos": "skipped: chronos is not installed",
            "state": {"cash": 999},
        }],
    )

    summary = client.get("/api/research/fastcast/summary").json()
    assert summary["empty"] is False
    assert summary["equity_start"] == pytest.approx(1000)
    assert summary["equity_now"] == pytest.approx(1004)
    assert summary["net"] == pytest.approx(4)
    assert summary["max_drawdown"] == pytest.approx(10)
    assert summary["fees"] == pytest.approx(0.018)
    assert summary["funding"] == pytest.approx(0.25)
    assert summary["trade_count"] == 3
    assert summary["win_rate"] == pytest.approx(1)
    assert summary["stale"] is False
    assert summary["paper"] is True

    page = client.get("/api/research/fastcast/fills?limit=2&offset=0").json()
    assert page["total"] == 3
    assert [row["id"] for row in page["rows"]] == [3, 2]
    older = client.get("/api/research/fastcast/fills?limit=2&offset=2").json()
    assert [row["id"] for row in older["rows"]] == [1]
    assert client.get("/api/research/fastcast/fills?limit=0").status_code == 400

    positions = client.get("/api/research/fastcast/positions").json()
    assert positions["positions"][0]["stop_roe"] == pytest.approx(-0.15)
    assert "state" not in positions
    health = client.get("/api/research/fastcast/health").json()
    assert health["legs"][0]["scored_holds"] == 2
    assert "state" not in health
    assert health["risk_gate"]["status"] == "open"
    points = client.get("/api/research/fastcast/equity").json()["points"]
    assert points[0]["equity"] == 1000
    assert points[1]["drawdown"] == 10
    assert points[-1]["drawdown"] == 0

    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    monkeypatch.setattr("volcast.api.routes_research.FASTTRADE_OUT", stale_dir)
    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    _write_jsonl(stale_dir / "fastcast-equity.jsonl", [
        {"time": old, "equity": 1000, "gross": 0, "net": 0, "drawdown": 0, "funding_paid": 0},
    ])
    assert client.get("/api/research/fastcast/summary").json()["stale"] is True


def _closes(bump: float = 0.0) -> pd.DataFrame:
    index = [1_700_000_000 + i * 3600 for i in range(8)]
    btc = [10 + i * 0.1 for i in range(8)]
    eth = [5 + i * 0.05 for i in range(8)]
    btc[-1] += bump
    eth[-1] += bump
    return pd.DataFrame({BTC: btc, ETH: eth}, index=index)


def _volume() -> dict[str, float]:
    return {BTC: 5_000_000.0, ETH: 5_000_000.0}


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class _FakeData:
    def __init__(self) -> None:
        self.markets = 0
        self.candles = 0
        self.funding = 0

    def list_markets(self, *, status=None, tickers=None):
        self.markets += 1
        assert status == "active"
        return [_market(BTC, 4.7, 20_000_000.0)]

    def candlesticks(self, ticker, *, start_ts, end_ts, period_interval):
        self.candles += 1
        assert period_interval == 60
        assert end_ts >= start_ts
        return [
            PerpCandle(
                end_ts=1_700_000_000 + i * 3600,
                open=4.0 + i * 0.01,
                high=4.1 + i * 0.01,
                low=3.9 + i * 0.01,
                close=4.0 + i * 0.01,
                volume_contracts=1,
                volume_notional=1000,
                open_interest_contracts=1,
            )
            for i in range(30)
        ]

    def funding_estimate(self, ticker):
        self.funding += 1
        return FundingEstimate(
            ticker=ticker,
            funding_rate=0.0,
            mark_price=4.7,
            next_funding_time="2026-12-08T16:00:00Z",
            premium_index=0.0,
        )


def _market(ticker: str, price: float, volume: float) -> PerpMarket:
    point = PricePoint(price, None)
    return PerpMarket(
        ticker=ticker,
        title=ticker,
        status="active",
        asset_class="Crypto",
        contract_size=0.0001,
        underlying_multiplier=1.0,
        tick_size=0.0001,
        last_price=price,
        bid=price,
        ask=price,
        volume_24h_notional=volume,
        open_interest_notional=None,
        leverage_estimate=4.0,
        funding_cap=0.02,
        funding_deadband=0.0001,
        reference_price=point,
        settlement_mark_price=point,
        liquidation_mark_price=point,
        fractional_trading=True,
        market_id=None,
    )
