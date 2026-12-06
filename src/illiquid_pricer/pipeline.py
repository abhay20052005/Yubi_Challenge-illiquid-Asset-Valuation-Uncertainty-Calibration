"""Glue: data generation, evaluation of sample + holdout, results file, service construction."""

from __future__ import annotations

import json
import platform
import time
from typing import Any

from .config import Config, resolve
from .evaluation.runner import EvalArtifacts, evaluate, invariant_summary
from .io.generator import generate
from .service.valuation import ValuationService

RESULTS = "src/results"


def generate_datasets(cfg: Config) -> None:
    generate(cfg, int(cfg.seed)).save(resolve(cfg.data["sample_dir"]))
    generate(cfg, int(cfg.data["holdout_seed"]), dict(cfg.data["holdout_overrides"])).save(
        resolve(cfg.data["holdout_dir"])
    )


def ensure_data(cfg: Config) -> None:
    if (
        not (resolve(cfg.data["sample_dir"]) / "trades.csv").exists()
        or not (resolve(cfg.data["holdout_dir"]) / "trades.csv").exists()
    ):
        generate_datasets(cfg)


def run_evaluation(cfg: Config) -> tuple[EvalArtifacts, dict[str, Any]]:
    ensure_data(cfg)
    t0 = time.perf_counter()
    sample = evaluate(cfg, resolve(cfg.data["sample_dir"]), "sample")
    holdout = evaluate(cfg, resolve(cfg.data["holdout_dir"]), "holdout (different seed, different shock)")
    inv = invariant_summary(cfg, sample.results, holdout.results)
    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "evaluation_seconds": round(time.perf_counter() - t0, 2),
        "sample": sample.results,
        "holdout": holdout.results,
        "invariants": inv,
    }
    out = resolve(RESULTS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=1, default=float))
    return sample, report


def build_service(art: EvalArtifacts) -> ValuationService:
    r = art.results
    return ValuationService(
        art.engine,
        art.md,
        art.state,
        r["online_final"]["inflation"],
        r["online_final"]["drift_active"],
        r["hw90_ref_bps"],
    )


def summary_lines(report: dict[str, Any]) -> list[str]:
    s, h = report["sample"], report["holdout"]
    lines = ["", "=" * 78, " Illiquid valuation engine - evaluation summary", "=" * 78]
    for name, r in (("sample", s), ("holdout", h)):
        cs = r["coverage"]["static"]["test_stationary"]["levels"]
        co = r["coverage"]["online"]
        lines.append(f"[{name}] trades={r['n_trades']} test={r['n_test_trades']} fit={r['timing_s']['fit']}s")
        lines.append(
            "   static coverage (stationary test): " + "  ".join(f"{k}:{v['coverage']:.3f}" for k, v in cs.items())
        )
        for reg in ("post_shock", "crunch"):
            key = f"regime:{reg}"
            if co[key]["n"]:
                lines.append(
                    f"   {reg:>10}: static 90%={r['coverage']['static'][key]['levels']['0.9']['coverage']:.3f}"
                    f"  online 90%={co[key]['levels']['0.9']['coverage']:.3f}  (n={co[key]['n']})"
                )
        if r["point"]:
            p = r["point"]
            lines.append(
                f"   RMSE vs fair (bps, stationary): engine {p['engine']['rmse_bps_stationary']}"
                f" | last-trade {p['last_trade']['rmse_bps_stationary']}"
                f" | rating-mean {p['rating_mean']['rmse_bps_stationary']}"
                f" | matrix {p['matrix_only']['rmse_bps_stationary']}"
            )
        lines.append(
            f"   CRPS {r['scores']['crps_bps']} bps  ECE {r['scores']['ece_stationary']}"
            f"  GBM raw-quantile 90% coverage {r['gbm_comparison']['raw_quantile_coverage90_test_stationary']}"
        )
    lines.append(
        "Invariant checks: " + "  ".join(f"{i['id']}={'PASS' if i['pass'] else 'FAIL'}" for i in report["invariants"])
    )
    lines.append(f"Results written to {RESULTS}/metrics.json  (evaluation {report['evaluation_seconds']}s)")
    lines.append("=" * 78)
    return lines
