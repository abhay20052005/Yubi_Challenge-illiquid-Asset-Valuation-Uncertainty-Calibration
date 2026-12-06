"""Stress lab: replay the test window with shocked trade data under FROZEN parameters (no refit)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..domain.conventions import SECTOR_TO_ID
from ..evaluation.online import run_online
from ..evaluation.runner import recovery_steps
from ..io.loader import MarketData, Trades
from .engine import ValuationEngine


def shocked_market(
    md: MarketData, start_day: int, widen_bps: float, sectors: list[str], crunch: float, stale_days: int, seed: int = 0
) -> tuple[MarketData, np.ndarray]:
    tr = md.trades
    after = tr.day >= start_day
    sec_ids = [SECTOR_TO_ID[s] for s in sectors] if sectors else list(SECTOR_TO_ID.values())
    hit = after & np.isin(md.instruments.sector[tr.bond], sec_ids)
    spread = tr.spread_bps + np.where(hit, widen_bps, 0.0)
    keep = np.ones(len(tr), bool)
    if crunch > 0:
        rng = np.random.default_rng(seed)
        keep &= ~(after & (rng.uniform(size=len(tr)) < crunch))
    if stale_days > 0:
        keep &= tr.day < md.calendar[-1] - stale_days
    new = Trades(tr.trade_id, tr.day, tr.bond, tr.clean_price, tr.size, tr.bid_ask, spread).subset(keep)
    return md.with_trades(new), keep


def run_stress(
    engine: ValuationEngine,
    md: MarketData,
    cfg: Any,
    widen_bps: float,
    sectors: list[str],
    crunch: float,
    stale_days: int,
    isin: str | None,
) -> dict[str, Any]:
    p = engine.params
    assert p is not None
    cal = md.calendar
    test_days = cal[cal >= p.split.calib_end]
    start = int(test_days[len(test_days) // 4])
    smd, _ = shocked_market(md, start, widen_bps, sectors, crunch, stale_days)
    st = engine.state(smd)
    tr = smd.trades
    stream = tr.day >= p.split.varfit_end
    b, d = tr.bond[stream], tr.day[stream]
    pred = engine.predict(st, b, d, d)
    lo, hi = engine.intervals(pred)
    y = tr.spread_bps[stream]
    onl = run_online(cfg, engine.calibrator, y, pred.mu, pred.sigma, pred.bucket)
    i90 = p.levels.index(0.9)
    hit_s = (y >= lo[:, i90]) & (y <= hi[:, i90])
    hit_o = (y >= onl.lo[:, i90]) & (y <= onl.hi[:, i90])
    s_idx = int(np.searchsorted(d, start))
    w = 150
    post = np.arange(len(y)) >= s_idx
    out: dict[str, Any] = {
        "shock_start": str(np.datetime64(start, "D")),
        "n_trades_after": int(post.sum()),
        "coverage90_after": {
            "static": round(float(hit_s[post].mean()), 4) if post.any() else None,
            "online": round(float(hit_o[post].mean()), 4) if post.any() else None,
        },
        "recovery_steps": {
            "static": recovery_steps(hit_s, s_idx, 0.9, w, 0.03),
            "online": recovery_steps(hit_o, s_idx, 0.9, w, 0.03),
        },
        "rolling": {
            "window": w,
            "shock_index": s_idx // 10,
            "static": np.convolve(hit_s, np.ones(w) / w, "valid")[::10].round(4).tolist(),
            "online": np.convolve(hit_o, np.ones(w) / w, "valid")[::10].round(4).tolist(),
        },
        "online_inflation": round(onl.inflation_last, 4),
    }
    return {"summary": out, "state": st, "inflation": onl.inflation_last, "drift": onl.drift_active_last}
