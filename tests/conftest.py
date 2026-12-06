"""Shared fixtures. Heavy objects are session-scoped; nothing is mutated across tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from hypothesis import settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from illiquid_pricer.config import load_config, resolve  # noqa: E402
from illiquid_pricer.evaluation.runner import EvalArtifacts, evaluate  # noqa: E402
from illiquid_pricer.io.generator import generate  # noqa: E402
from illiquid_pricer.io.loader import MarketData, load_frames  # noqa: E402

settings.register_profile("ci", derandomize=True, deadline=None, database=None)
settings.load_profile("ci")


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def sample_art(cfg) -> EvalArtifacts:
    return evaluate(cfg, resolve(cfg.data["sample_dir"]), "sample")


@pytest.fixture(scope="session")
def small_market(cfg):
    """A small, fast synthetic market for fit-level invariants."""
    return generate(cfg, 123, {"n_bonds": 300, "n_issuers": 90, "n_days": 300})


@pytest.fixture(scope="session")
def small_md(small_market) -> MarketData:
    m = small_market
    return load_frames(m.instruments, m.trades, m.curve)
