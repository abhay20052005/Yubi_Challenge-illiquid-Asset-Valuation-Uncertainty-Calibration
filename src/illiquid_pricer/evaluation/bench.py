"""Reproducible benchmark: accuracy/calibration across seeds (bootstrap CIs) + latency/throughput/memory."""

from __future__ import annotations

import json
import os
import platform
import resource
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config, resolve
from ..io.generator import generate
from .runner import evaluate


def _ci(x: list[float], rng: np.random.Generator, reps: int = 2000) -> dict[str, Any]:
    a = np.asarray(x, float)
    boots = a[rng.integers(0, len(a), (reps, len(a)))].mean(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean": round(float(a.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def run_bench(cfg: Config) -> dict[str, Any]:
    b = cfg.bench
    rng = np.random.default_rng(0)
    per_seed: list[dict[str, float]] = []
    for seed in b["seeds"]:
        with tempfile.TemporaryDirectory() as td:
            generate(
                cfg,
                int(seed),
                {"n_bonds": int(b["n_bonds"]), "n_days": int(b["n_days"]), "n_issuers": int(b["n_bonds"]) // 4},
            ).save(Path(td))
            r = evaluate(cfg, Path(td), f"seed {seed}").results
        cs, co = r["coverage"]["static"], r["coverage"]["online"]
        per_seed.append(
            {
                "seed": seed,
                "fit_s": r["timing_s"]["fit"],
                "cov90_stationary": cs["test_stationary"]["levels"]["0.9"]["coverage"],
                "cov95_stationary": cs["test_stationary"]["levels"]["0.95"]["coverage"],
                "cov90_post_shock_static": cs["regime:post_shock"]["levels"]["0.9"]["coverage"],
                "cov90_post_shock_online": co["regime:post_shock"]["levels"]["0.9"]["coverage"],
                "ece": r["scores"]["ece_stationary"],
                "crps_bps": r["scores"]["crps_bps"],
                "rmse_engine": r["point"]["engine"]["rmse_bps_stationary"],
                "rmse_last_trade": r["point"]["last_trade"]["rmse_bps_stationary"],
                "rmse_matrix": r["point"]["matrix_only"]["rmse_bps_stationary"],
                "rmse_rating_mean": r["point"]["rating_mean"]["rmse_bps_stationary"],
            }
        )
        print(f"seed {seed}: {per_seed[-1]}", flush=True)
    summary = {k: _ci([s[k] for s in per_seed], rng) for k in per_seed[0] if k != "seed"}

    # latency on the bundled sample
    from ..pipeline import build_service

    art = evaluate(cfg, resolve(cfg.data["sample_dir"]), "sample")
    svc = build_service(art)
    isins = [str(i) for i in art.md.instruments.isin]
    qs = [svc.resolve(i, None, None) for i in isins]
    svc.value(qs[:5])
    lat = []
    for k in range(int(b["latency_reps"])):
        t = time.perf_counter()
        svc.value([qs[k % len(qs)]])
        lat.append((time.perf_counter() - t) * 1e3)
    batch_t = []
    for _ in range(5):
        t = time.perf_counter()
        svc.value(qs)
        batch_t.append(time.perf_counter() - t)
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    bt = float(np.median(batch_t))
    perf = {
        "single_latency_ms": {"p50": round(float(p50), 3), "p95": round(float(p95), 3), "p99": round(float(p99), 3)},
        "batch_size": len(qs),
        "batch_latency_s_median": round(bt, 4),
        "throughput_instruments_per_s": round(len(qs) / bt, 1),
        "fit_s_sample": art.results["timing_s"]["fit"],
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    out = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "processor": platform.processor() or "n/a",
        },
        "bench_universe": {"n_bonds": b["n_bonds"], "n_days": b["n_days"], "seeds": b["seeds"]},
        "per_seed": per_seed,
        "summary": summary,
        "performance": perf,
    }
    p = resolve("src/results")
    p.mkdir(parents=True, exist_ok=True)
    (p / "bench.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"summary": summary, "performance": perf}, indent=1))
    return out
