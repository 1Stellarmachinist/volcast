"""Score Chronos-2 against Kalshi's own prices, locally.

Mirrors the Colab notebook, but runs here on CPU because the workload is small:
one forecast per unique (event, timestamp), not per row. ~70 forward passes.

Writes chronos-predictions.csv and prints the Brier comparison against the bar.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPORT = Path(r"C:\Users\Daniel\fasttrade\live\out\colab-export.json")
OUT_CSV = Path(r"C:\Users\Daniel\fasttrade\live\out\chronos-predictions.csv")
OUT_JSON = Path(r"C:\Users\Daniel\fasttrade\live\out\chronos-summary.json")
MODEL = "amazon/chronos-2"
MAX_JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000


def main() -> int:
    payload = json.loads(EXPORT.read_text(encoding="utf-8"))
    rows = payload["rows"]
    print(f"loaded {len(rows)} rows, {len({r['event'] for r in rows})} events", flush=True)

    # One forecast job per (event, timestamp): every strike in an hourly event
    # shares the same underlying price distribution.
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["event"], r["at"]), []).append(r)
    jobs = list(groups.items())[:MAX_JOBS]
    print(f"forecast jobs: {len(jobs)}", flush=True)

    frames = []
    for i, (_key, members) in enumerate(jobs):
        ctx = np.asarray(members[0]["context"], dtype=float)
        rets = np.diff(np.log(ctx))
        if len(rets) < 8:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "id": f"job{i}",
                    "timestamp": pd.date_range("2020-01-01", periods=len(rets), freq="min"),
                    "target": rets,
                }
            )
        )
    context_df = pd.concat(frames, ignore_index=True)

    from chronos import Chronos2Pipeline

    print("loading model (first run downloads ~500MB)...", flush=True)
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cpu")
    print("model ready, predicting...", flush=True)

    pred = pipe.predict_df(
        context_df,
        prediction_length=1,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
        batch_size=16,
    )
    print("prediction done", flush=True)

    stats: dict[tuple[str, int], tuple[float, float]] = {}
    for i, key in enumerate(j for j, _ in jobs):
        sub = pred[pred["id"] == f"job{i}"] if "id" in pred.columns else pred
        if len(sub) == 0:
            continue
        q10 = float(sub["0.1"].iloc[0])
        q50 = float(sub["0.5"].iloc[0])
        q90 = float(sub["0.9"].iloc[0])
        sigma = (q90 - q10) / (2.0 * 1.2815515655446004)
        stats[key] = (q50, sigma)

    def phi(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    out = []
    missing = 0
    for r in rows:
        st = stats.get((r["event"], r["at"]))
        if st is None:
            missing += 1
            continue
        mu1, sig1 = st
        steps = max(r["hoursLeft"] * 60.0, 1.0)
        mu = mu1 * steps
        sig = sig1 * math.sqrt(steps)
        if not math.isfinite(sig) or sig <= 1e-9:
            missing += 1
            continue
        z = (math.log(r["strike"] / r["spot"]) - mu) / sig
        p = 1.0 - phi(z)
        if not (0.0 <= p <= 1.0):
            missing += 1
            continue
        out.append(
            {
                **{k: r[k] for k in ("ticker", "event", "series", "at", "frac",
                                    "strike", "spot", "mid", "bid", "ask", "outcome")},
                "pChronos": p,
                "pDrift": r.get("pDrift"),
            }
        )

    print(f"scored {len(out)} rows, missing {missing}", flush=True)
    if not out:
        return 1

    df = pd.DataFrame(out)
    truth = df["outcome"].to_numpy(dtype=float)

    def brier(p: np.ndarray) -> float:
        return float(np.mean((np.asarray(p, dtype=float) - truth) ** 2))

    b_market = brier(df["mid"])
    b_chronos = brier(df["pChronos"])
    base = float(truth.mean())
    b_base = brier(np.full(len(df), base))
    b_drift = brier(df["pDrift"].astype(float)) if df["pDrift"].notna().all() else None

    print("\n=== Brier score (lower is better) ===", flush=True)
    print(f"  Kalshi market price   {b_market:.4f}   <- the bar", flush=True)
    print(f"  Chronos-2             {b_chronos:.4f}", flush=True)
    if b_drift is not None:
        print(f"  realised-vol Gaussian {b_drift:.4f}", flush=True)
    print(f"  base rate             {b_base:.4f}", flush=True)
    verdict = "MODEL beats the market" if b_chronos < b_market else "MARKET wins -- no edge"
    print(f"\n  VERDICT: {verdict}", flush=True)
    print(f"  events: {df['event'].nunique()}  rows: {len(df)}", flush=True)

    df.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "brier_market": b_market,
                "brier_chronos": b_chronos,
                "brier_drift": b_drift,
                "brier_base": b_base,
                "rows": len(df),
                "events": int(df["event"].nunique()),
                "verdict": verdict,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {OUT_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
