#!/usr/bin/env python3
"""Measure CryptoGuard's own cost: per-window compute time and agent CPU / memory.

    python scripts/measure_overhead.py --windows 60 --window 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cryptoguard.config import load_config  # noqa: E402
from cryptoguard.detector import Detector  # noqa: E402
from cryptoguard.explainer import Explainer  # noqa: E402
from cryptoguard.model import BaselineModel  # noqa: E402
from cryptoguard.monitor import run_monitor  # noqa: E402
from cryptoguard.simulator import generate_normal, generate_test  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=60)
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "overhead.json"))
    a = ap.parse_args()
    out = {}

    # 1) model costs on the simulated server (7-day model, as in the paper)
    train, calib = generate_normal(7, seed=0), generate_normal(1, seed=100, start_day=7)
    test, _ = generate_test(3, seed=1000, start_day=8)
    t0 = time.perf_counter()
    model = BaselineModel().fit(train, calib)
    out["train_seconds_7_days"] = time.perf_counter() - t0
    exp = Explainer(model)
    rows = [test.iloc[[i]] for i in np.random.default_rng(0).choice(len(test), 200, replace=False)]
    t = []
    for r in rows:
        s = time.perf_counter(); model.score(r); t.append(time.perf_counter() - s)
    out["score_ms_per_window"] = {"median": 1000 * float(np.median(t)), "p95": 1000 * float(np.quantile(t, .95))}
    t = []
    for r in rows[:100]:
        s = time.perf_counter(); exp.explain(r); t.append(time.perf_counter() - s)
    out["explain_ms_per_window"] = {"median": 1000 * float(np.median(t)), "p95": 1000 * float(np.quantile(t, .95))}
    det = Detector(model, explainer=exp)
    t = []
    for r in rows:
        s = time.perf_counter(); det.process(r); t.append(time.perf_counter() - s)
    out["decide_ms_per_window"] = {"median": 1000 * float(np.median(t)), "p95": 1000 * float(np.quantile(t, .95))}
    import pickle
    out["model_size_kb"] = len(pickle.dumps(model)) / 1024

    # 2) live agent overhead on this host
    cfg = load_config()
    cfg["collector"]["window_seconds"] = a.window
    cfg["response"]["notify"]["log_file"] = str(ROOT / "logs" / "overhead_alerts.jsonl")
    me = psutil.Process()
    marks = []      # (cpu, wall) after each window; the first one excludes start-up cost

    def on_event(_ev):
        marks.append((sum(me.cpu_times()[:2]), time.time()))
    run_monitor(cfg, model, max_windows=a.windows + 1, verbose=False, on_event=on_event)
    (c0, w0), (c1, w1) = marks[0], marks[-1]
    out["live"] = {"windows": a.windows, "window_seconds": a.window, "wall_seconds": w1 - w0,
                   "agent_cpu_seconds": c1 - c0,
                   "agent_cpu_percent_of_one_core": 100 * (c1 - c0) / (w1 - w0),
                   "agent_cpu_percent_of_machine": 100 * (c1 - c0) / (w1 - w0) / (psutil.cpu_count() or 1),
                   "agent_rss_mb": me.memory_info().rss / 2**20, "cpu_count": psutil.cpu_count()}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
