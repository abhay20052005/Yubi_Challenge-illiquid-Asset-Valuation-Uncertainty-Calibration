"""CLI:  python -m illiquid_pricer {generate|evaluate|serve|run|bench} [--set key=value ...]"""

from __future__ import annotations

import argparse
import sys
import time

from .config import SRC_DIR, load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="illiquid_pricer")
    ap.add_argument("command", choices=["generate", "evaluate", "serve", "run", "bench"])
    ap.add_argument(
        "--set", action="append", default=[], help="override config, e.g. --set calibration.online.aci_gamma=0.02"
    )
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    from . import pipeline

    if a.command == "generate":
        pipeline.generate_datasets(cfg)
        print("datasets written to", cfg.data["sample_dir"], "and", cfg.data["holdout_dir"])
        return 0
    if a.command == "bench":
        from .evaluation.bench import run_bench

        run_bench(cfg)
        return 0
    t0 = time.perf_counter()
    art, report = pipeline.run_evaluation(cfg)
    print("\n".join(pipeline.summary_lines(report)), flush=True)
    if a.command == "evaluate":
        return 0 if all(i["pass"] for i in report["invariants"]) else 1
    import uvicorn

    from .api.app import create_app

    app = create_app(pipeline.build_service(art), cfg, report, SRC_DIR / "frontend" / "dist")
    host, port = cfg.api["host"], int(cfg.api["port"])
    print(
        f"Pipeline ready in {time.perf_counter() - t0:.1f}s. Frontend + API at http://localhost:{port}  "
        f"(OpenAPI docs: http://localhost:{port}/docs)",
        flush=True,
    )
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
