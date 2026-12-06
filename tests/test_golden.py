"""Regression: fixed seed + fixed config must reproduce archived numbers."""

import json
from pathlib import Path

import pytest

from illiquid_pricer.pipeline import build_service

GOLDEN = json.loads((Path(__file__).parent / "golden" / "golden_values.json").read_text())


def test_golden_values(sample_art):
    svc = build_service(sample_art)
    for isin, g in GOLDEN.items():
        r = svc.value([svc.resolve(isin, None, None)])[0]
        assert r["point"]["spread_bps"] == pytest.approx(g["spread_bps"], rel=1e-6, abs=1e-4)
        assert r["point"]["clean_price"] == pytest.approx(g["clean_price"], rel=1e-7)
        assert r["uncertainty"]["sigma_bps"] == pytest.approx(g["sigma_bps"], rel=1e-6)
        assert r["intervals"][2]["spread_bps"] == pytest.approx(g["int90"], rel=1e-6)
