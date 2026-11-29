#!/usr/bin/env python3
"""Additional experiments for the paper:

  * sensitivity to the point-anomaly threshold quantile
  * sensitivity to the amount of normal training data
  * per-window processing cost of each pipeline stage

    python scripts/extra_experiments.py --out results
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cryptoguard.collector import TelemetryCollector  # noqa: E402
from cryptoguard.detector import Detector  # noqa: E402
from cryptoguard.evaluate import _CachedShares, is_weekly_job_window, score_method  # noqa: E402
from cryptoguard.explainer import Explainer  # noqa: E402
from cryptoguard.model import BaselineModel  # noqa: E402
from cryptoguard.simulator import generate_normal, generate_test  # noqa: E402
from cryptoguard.threat_intel import ThreatIntel  # noqa: E402


def quantile_and_training(seeds, out: Path) -> None:
    rows_q, rows_d = [], []
    for seed in seeds:
        test, events = generate_test(3, seed=seed + 1000, start_day=8)
        calib = generate_normal(1, seed=seed + 100, start_day=7)
        # ---- threshold quantile (same forest; threshold and CUSUM recalibrated)
        train = generate_normal(7, seed=seed, start_day=0)
        weekly = (train["scenario"] == "weekly_report").to_numpy()
        base = BaselineModel(random_state=seed).fit(train, calib, cusum_exclude=weekly)
        shares = (base.cusum_shares(train), base.cusum_shares(calib))
        cache = _CachedShares(Explainer(base), test)
        cal_scores = base.score(calib)
        for q in (0.99, 0.995, 0.999):
            m = copy.copy(base)
            m.threshold_quantile = q
            m.threshold = float(np.quantile(cal_scores, q))
            m.calibrate_cusum(train, calib, weekly, shares)
            v = Detector(m, explainer=cache, maintenance=is_weekly_job_window).run(test)
            r = score_method(f"q={q}", test, events, v["alert"].to_numpy(), v["confidence"].to_numpy(), 3)
            rows_q.append(dict(r, quantile=q, seed=seed))
        # ---- amount of normal training data
        for days in (1, 3, 7):
            tr = generate_normal(days, seed=seed, start_day=7 - days)   # always ends the day before calib
            wk = (tr["scenario"] == "weekly_report").to_numpy()
            m = BaselineModel(random_state=seed).fit(tr, calib, cusum_exclude=wk if wk.any() else None)
            v = Detector(m, explainer=Explainer(m), maintenance=is_weekly_job_window).run(test)
            r = score_method(f"days={days}", test, events, v["alert"].to_numpy(), v["confidence"].to_numpy(), 3)
            rows_d.append(dict(r, train_days=days, seed=seed))
        print(f"seed {seed} done", flush=True)
    pd.DataFrame(rows_q).to_csv(out / "quantile_sensitivity_per_seed.csv", index=False)
    pd.DataFrame(rows_d).to_csv(out / "training_days_per_seed.csv", index=False)


def timing(out: Path, reps: int = 200) -> None:
    train = generate_normal(7, seed=0)
    calib = generate_normal(1, seed=100, start_day=7)
    test, _ = generate_test(3, seed=1000, start_day=8)
    weekly = (train["scenario"] == "weekly_report").to_numpy()
    t0 = time.perf_counter()
    m = BaselineModel(random_state=0).fit(train, calib, cusum_exclude=weekly)
    fit_s = time.perf_counter() - t0
    exp = Explainer(m)
    det = Detector(m, explainer=exp, maintenance=is_weekly_job_window)
    rows = test.sample(reps, random_state=0).index

    def bench(fn):
        ts = []
        for i in rows:
            r = test.loc[[i]]
            s = time.perf_counter()
            fn(r)
            ts.append((time.perf_counter() - s) * 1000)
        return ts

    res = {
        "score_ms": bench(lambda r: m.score(r)),
        "shap_share_ms": bench(lambda r: exp.compute_share(r)),
        "explain_ms": bench(lambda r: exp.explain(r)),
        "detector_ms": bench(lambda r: det.process(r)),
    }
    # collector processing cost (process + connection scan), excluding the CPU-sampling sleep
    col = TelemetryCollector(ThreatIntel.load(), window_seconds=0.0, sample_seconds=0.0)
    scan = []
    for _ in range(50):
        s = time.perf_counter()
        col._process_snapshot()
        col._connections()
        scan.append((time.perf_counter() - s) * 1000)
    res["collector_scan_ms"] = scan
    summary = {k: {"median": float(np.median(v)), "p95": float(np.quantile(v, 0.95)),
                   "p99": float(np.quantile(v, 0.99))} for k, v in res.items()}
    summary["fit_seconds"] = fit_s
    summary["train_windows"] = len(train)
    import os
    import platform
    summary["host"] = {"cpus": os.cpu_count(), "python": platform.python_version(),
                       "platform": platform.platform()}
    (out / "timing.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({k: pd.Series(v) for k, v in res.items()}).to_csv(out / "timing_samples.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    timing(out)
    quantile_and_training(range(a.seeds), out)
