"""Regenerate the golden regression file (run only after an intentional model change)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from illiquid_pricer.config import load_config, resolve  # noqa: E402
from illiquid_pricer.evaluation.runner import evaluate  # noqa: E402
from illiquid_pricer.pipeline import build_service  # noqa: E402

GOLDEN_INDEX = [0, 2, 23, 100, 500, 899]  # instrument positions (all liquidity buckets represented)


def golden_values() -> dict:
    cfg = load_config()
    svc = build_service(evaluate(cfg, resolve(cfg.data["sample_dir"]), "sample"))
    out = {}
    for isin in [str(svc.md.instruments.isin[i]) for i in GOLDEN_INDEX]:
        r = svc.value([svc.resolve(isin, None, None)])[0]
        out[isin] = {
            "spread_bps": r["point"]["spread_bps"],
            "clean_price": r["point"]["clean_price"],
            "sigma_bps": r["uncertainty"]["sigma_bps"],
            "int90": r["intervals"][2]["spread_bps"],
        }
    return out


if __name__ == "__main__":
    (Path(__file__).parent / "golden" / "golden_values.json").write_text(json.dumps(golden_values(), indent=1))
