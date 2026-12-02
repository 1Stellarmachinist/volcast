"""Run Chronos-2 against the Kalshi export, locally.

The question: can a general time-series model beat a well-calibrated market?

    Kalshi market price   Brier 0.0404   <- the bar
    realised-vol Gaussian Brier 0.0445   (already lost)

Forecast per unique (event, timestamp), not per strike: all ~50 strikes in one
hourly event share a single BTC price distribution. That is the difference
between ~70 forward passes and ~2,000.

Horizon handling matters and is easy to get wrong: the context is 1-minute
returns, so reaching a horizon of 57 minutes needs 57 predicted steps, combined
by summing means and variances -- not one step scaled up.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EXPORT = Path(os.environ.get(
    "EXPORT_PATH", r"C:\Users\Daniel\fasttrade\live\out\colab-export.json"))
OUT_CSV = EXPORT.parent / "chronos-predictions.csv"
OUT_JSON = EXPORT.parent / "chronos-summary.json"
MODEL_ID = os.environ.get("CHRONOS_MODEL", "amazon/chronos-2")
BATCH = int(os.environ.get("CHRONOS_BATCH", "8"))


def phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def main() -> int:
    if not EXPORT.is_file():
        print(f"missing export: {EXPORT}")
        return 1

    payload = json.loads(EXPORT.read_text(encoding="utf-8"))
    rows = payload["rows"]
    print(f"rows {len(rows)}, events {len({r['event'] for r in rows})}")

    # One job per (event, timestamp). Members share one BTC distribution.
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["event"], r["at"]), []).append(r)

    # Steps are minutes. The longest horizon decides prediction_length.
    max_steps = 1
    for members in groups.values():
        steps = max(1, int(round(members[0]["hoursLeft"] * 60.0)))
        max_steps = max(max_steps, min(steps, 120))
    print(f"jobs {len(groups)}, prediction_length {max_steps} minutes")

    frames = []
    job_keys: list[tuple] = []
    for i, (key, members) in enumerate(groups.items()):
        ctx = np.asarray(members[0]["context"], dtype=float)
        if ctx.size < 20:
            continue
        rets = np.diff(np.log(ctx))
        frames.append(pd.DataFrame({
            "id": f"job{i}",
            "timestamp": pd.date_range("2020-01-01", periods=len(rets), freq="min"),
            "target": rets,
        }))
        job_keys.append(key)

    if not frames:
        print("no usable context")
        return 1

    context_df = pd.concat(frames, ignore_index=True)
    print(f"context rows {len(context_df)} across {len(job_keys)} jobs")

    from chronos import Chronos2Pipeline

    device = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
    except Exception:
        pass
    print(f"device {device}; loading {MODEL_ID} (first run downloads ~500MB)")

    pipe = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map=device)

    pred = pipe.predict_df(
        context_df,
        prediction_length=max_steps,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
        batch_size=BATCH,
    )
    print(f"forecast rows {len(pred)}; columns {list(pred.columns)[:8]}")

    stats: dict[tuple, tuple[float, float, float]] = {}
    for i, key in enumerate(job_keys):
        if "id" in pred.columns:
            sub = pred[pred["id"] == f"job{i}"]
        else:
            sub = pred
        if len(sub) == 0:
            continue
        q10 = sub["0.1"].to_numpy(dtype=float)
        q50 = sub["0.5"].to_numpy(dtype=float)
        q90 = sub["0.9"].to_numpy(dtype=float)
        sigma_step = (q90 - q10) / (2.0 * 1.2815515655446004)
        stats[key] = (q50, sigma_step, sub)

    out = []
    missing = 0
    for r in rows:
        st = stats.get((r["event"], r["at"]))
        if st is None:
            missing += 1
            continue
        q50, sigma_step, _ = st
        steps = max(1, min(int(round(r["hoursLeft"] * 60.0)), len(q50)))
        mu = float(np.nansum(q50[:steps]))
        var = float(np.nansum(sigma_step[:steps] ** 2))
        sig = math.sqrt(var) if var > 0 else 0.0
        if not math.isfinite(sig) or sig <= 1e-12:
            missing += 1
            continue
        z = (math.log(r["strike"] / r["spot"]) - mu) / sig
        p = 1.0 - phi(z)
        if not (0.0 <= p <= 1.0):
            missing += 1
            continue
        out.append({
            "ticker": r["ticker"], "event": r["event"], "series": r["series"],
            "at": r["at"], "frac": r["frac"], "strike": r["strike"],
            "spot": r["spot"], "mid": r["mid"], "bid": r["bid"], "ask": r["ask"],
            "outcome": r["outcome"], "pChronos": round(p, 6),
        })

    print(f"scored {len(out)} rows, missing {missing}")
    if not out:
        return 1

    df = pd.DataFrame(out)
    b_market = float(np.mean((df["mid"] - df["outcome"]) ** 2))
    b_model = float(np.mean((df["pChronos"] - df["outcome"]) ** 2))
    base = float(df["outcome"].mean())
    b_base = float(np.mean((base - df["outcome"]) ** 2))

    print()
    print(f"  Kalshi market price   {b_market:.4f}")
    print(f"  Chronos-2             {b_model:.4f}")
    print(f"  base rate             {b_base:.4f}")
    print()
    verdict = "MODEL beats the market" if b_model < b_market else "MARKET wins -- no edge"
    print(f"  VERDICT: {verdict} (diff {(b_market - b_model) * 1000:+.2f} thousandths)")

    df.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps({
        "brier_market": round(b_market, 6),
        "brier_chronos": round(b_model, 6),
        "brier_base": round(b_base, 6),
        "rows": len(df),
        "events": int(df["event"].nunique()),
        "model": MODEL_ID,
        "verdict": verdict,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_CSV}")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
