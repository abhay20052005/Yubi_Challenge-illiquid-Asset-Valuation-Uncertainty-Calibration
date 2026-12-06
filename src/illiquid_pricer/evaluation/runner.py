"""Headless evaluation: fit -> point-in-time predictions -> static + online calibration -> metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..config import Config
from ..domain.analytics import build_cashflows, dirty_from_curve, to_days
from ..domain.conventions import BUCKETS
from ..io.loader import MarketData, load_dir
from ..service.engine import MarketState, Prediction, ValuationEngine
from .metrics import (
    binomial_ok,
    block_bootstrap_rmse_diff,
    coverage,
    crps_from_quantiles,
    diebold_mariano,
    pit_histogram,
    rmse,
    winkler,
)
from .online import OnlineResult, run_online

RG_NAMES = ("AAA..AA-", "A+..A-", "BBB+..BBB-")


@dataclass
class EvalArtifacts:
    engine: ValuationEngine
    md: MarketData
    state: MarketState
    pred: Prediction
    online: OnlineResult
    results: dict[str, Any]


def _rating_trailing_mean(md: MarketData, window: int = 30) -> np.ndarray:
    """Baseline: mean observed spread of same-rating bonds over the previous `window` days."""
    tr, ins = md.trades, md.instruments
    r = ins.rating[tr.bond]
    out = np.full(len(tr), np.nan)
    for g in np.unique(r):
        m = np.nonzero(r == g)[0]
        d, y = tr.day[m], tr.spread_bps[m]
        cs = np.concatenate([[0.0], np.cumsum(y)])
        hi = np.searchsorted(d, d, side="left")
        lo = np.searchsorted(d, d - window, side="left")
        cnt = hi - lo
        out[m] = np.where(cnt > 0, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan)
    return np.where(np.isnan(out), np.nanmean(tr.spread_bps), out)


def _cov_table(
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    levels: tuple[float, ...],
    groups: dict[str, np.ndarray],
    tol: float,
    z: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, m in groups.items():
        n = int(m.sum())
        out[name] = {"n": n, "levels": {}}
        for k, lv in enumerate(levels):
            c = coverage(y[m], lo[m, k], hi[m, k])
            out[name]["levels"][str(lv)] = {"coverage": round(c, 4), "ok": binomial_ok(c, lv, n, tol, z) if n else None}
    return out


def _price_err(md: MarketData, bond: np.ndarray, day: np.ndarray, s_est: np.ndarray, s_true: np.ndarray) -> np.ndarray:
    ins = md.instruments
    cf = build_cashflows(ins.coupon[bond], ins.freq[bond], ins.maturity_day[bond], day)
    zr = md.curves.zero_rates(day, cf.times)
    return dirty_from_curve(cf, zr, s_est / 1e4) - dirty_from_curve(cf, zr, s_true / 1e4)


def recovery_steps(hit: np.ndarray, start: int, nominal: float, window: int, tol: float) -> int | None:
    """Steps after `start` until rolling coverage (window) is back within tol of nominal."""
    if start >= len(hit):
        return None
    c = np.convolve(hit.astype(float), np.ones(window) / window, mode="valid")
    idx = np.arange(window - 1, len(hit))
    ok = (idx >= start + window) & (c >= nominal - tol)
    first = np.nonzero(ok)[0]
    return int(idx[first[0]] - start) if len(first) else None


def evaluate(cfg: Config, data_dir: Path, label: str, rng_seed: int = 0) -> EvalArtifacts:
    t0 = time.perf_counter()
    md = load_dir(data_dir)
    t_load = time.perf_counter() - t0
    eng = ValuationEngine(cfg)
    t1 = time.perf_counter()
    params = eng.fit(md)
    calib = eng.calibrator
    t_fit = time.perf_counter() - t1
    st = eng.state(md)
    tr, ins = md.trades, md.instruments
    t2 = time.perf_counter()
    pred = eng.predict(st, tr.bond, tr.day, tr.day)
    t_pred = time.perf_counter() - t2
    lo, hi = eng.intervals(pred)
    levels = params.levels
    sp = params.split
    y = tr.spread_bps
    test = tr.day >= sp.calib_end
    stream = tr.day >= sp.varfit_end
    t3 = time.perf_counter()
    onl = run_online(cfg, calib, y[stream], pred.mu[stream], pred.sigma[stream], pred.bucket[stream])
    t_online = time.perf_counter() - t3
    olo, ohi = np.zeros_like(lo), np.zeros_like(hi)
    olo[stream], ohi[stream] = onl.lo, onl.hi

    # optional ground truth (synthetic data only)
    truth_path = data_dir / "truth_trades.csv"
    fair = None
    if truth_path.exists():
        tt = pd.read_csv(truth_path).set_index("trade_id")
        fair = tt.loc[tr.trade_id, "fair_spread_bps"].to_numpy(float)
    reg_path = data_dir / "regimes.csv"
    regime_labelled = reg_path.exists()
    regime = np.array(["normal"] * len(tr), dtype=object)
    if reg_path.exists():
        rg = pd.read_csv(reg_path)
        rmap = dict(zip(to_days(pd.to_datetime(rg["date"]).values).tolist(), rg["regime"], strict=True))
        regime = np.array([rmap.get(int(d), "normal") for d in tr.day], dtype=object)

    tol, zc = cfg.invariants["coverage_tol_pts"], cfg.invariants["coverage_z"]
    rgrp = np.where(ins.rating[tr.bond] <= 3, 0, np.where(ins.rating[tr.bond] <= 6, 1, 2))
    stationary = test & (regime == "normal")
    groups_static = {"test_all": test, "test_stationary": stationary}
    groups_static.update({f"bucket:{b}": stationary & (pred.bucket == i) for i, b in enumerate(BUCKETS)})
    groups_static.update({f"rating:{n}": stationary & (rgrp == i) for i, n in enumerate(RG_NAMES)})
    groups_static.update({f"regime:{r}": test & (regime == r) for r in ("normal", "post_shock", "crunch")})
    cov_static = _cov_table(y, lo, hi, levels, groups_static, tol, zc)
    cov_online = _cov_table(y, olo, ohi, levels, groups_static, tol, zc)

    i90 = levels.index(0.9)
    yt, mt, sgt = y[test], pred.mu[test], pred.sigma[test]
    widths = {
        f"bucket:{b}": {
            str(lv): round(float(np.median(hi[test & (pred.bucket == i), k] - lo[test & (pred.bucket == i), k])), 3)
            if np.any(test & (pred.bucket == i))
            else None
            for k, lv in enumerate(levels)
        }
        for i, b in enumerate(BUCKETS)
    }
    rel_levels = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rel = []
    nb, mg = len(BUCKETS), cfg.calibration["mondrian_min_group"]
    for lv in rel_levels:
        qb = calib.q_at(float(lv), nb, mg)
        half = qb[pred.bucket] * pred.sigma
        c = coverage(y[stationary], (pred.mu - half)[stationary], (pred.mu + half)[stationary])
        rel.append({"nominal": float(lv), "empirical": round(c, 4)})
    ece = float(np.mean([abs(r["empirical"] - r["nominal"]) for r in rel]))
    pit = calib.pit(y[stationary], pred.mu[stationary], pred.sigma[stationary])
    pit_h, pit_p = pit_histogram(pit)

    point: dict[str, Any] = {}
    sig_tests: list[dict[str, Any]] = []
    if fair is not None:
        last = st.last_trade(tr.bond, tr.day)
        rmean = _rating_trailing_mean(md)
        base_last = np.where(last >= 0, tr.spread_bps[np.maximum(last, 0)], rmean)
        cands = {
            "engine": pred.mu,
            "model_only": pred.mu_model,
            "matrix_only": pred.mu_matrix,
            "hbm_only": pred.hbm,
            "last_trade": base_last,
            "rating_mean": rmean,
        }
        clean_fair = test & (regime == "normal")
        for name, est in cands.items():
            e = est - fair
            point[name] = {
                "rmse_bps_test": round(rmse(e[test]), 3),
                "rmse_bps_stationary": round(rmse(e[clean_fair]), 3),
                "mae_bps_test": round(float(np.mean(np.abs(e[test]))), 3),
                "bias_bps_test": round(float(np.mean(e[test])), 3),
            }
        pe = _price_err(md, tr.bond[test], tr.day[test], pred.mu[test], fair[test])
        point["engine"]["rmse_price_test"] = round(rmse(pe), 5)
        rng = np.random.default_rng(rng_seed)
        for base in ("last_trade", "rating_mean", "matrix_only", "hbm_only"):
            ea, eb = cands[base][test] - fair[test], pred.mu[test] - fair[test]
            stat, p = diebold_mariano(ea**2, eb**2, tr.day[test])
            d, dlo, dhi = block_bootstrap_rmse_diff(ea, eb, tr.day[test], 500, rng)
            sig_tests.append(
                {
                    "baseline": base,
                    "dm_stat": round(stat, 3),
                    "dm_p": float(f"{p:.3g}"),
                    "rmse_improvement_bps": round(d, 3),
                    "ci95": [round(dlo, 3), round(dhi, 3)],
                }
            )
        cov_fair = coverage(fair[stationary], lo[stationary, i90], hi[stationary, i90])
        point["coverage90_vs_fair_value_stationary"] = round(cov_fair, 4)

    # comparison model: gradient boosting quantiles WITHOUT conformal calibration
    feats = np.column_stack(
        [
            ins.rating[tr.bond],
            ins.sector[tr.bond],
            (ins.maturity_day[tr.bond] - tr.day) / 365,
            ins.coupon[tr.bond],
            ins.seniority[tr.bond],
            np.log(ins.outstanding[tr.bond]),
            pred.mu_model - pred.hbm,
            np.log(pred.bid_ask_eff),
            pred.illiquidity,
        ]
    )
    tr_m = tr.day < sp.train_end
    gb = cfg.model["gbm_comparison"]
    qs = {}
    for a in (0.05, 0.5, 0.95):
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=a,
            max_iter=gb["max_iter"],
            learning_rate=gb["learning_rate"],
            max_leaf_nodes=gb["max_leaf_nodes"],
            min_samples_leaf=gb["min_samples_leaf"],
            random_state=0,
        )
        qs[a] = m.fit(feats[tr_m], y[tr_m]).predict(feats)
    gbm = {
        "raw_quantile_coverage90_test_stationary": round(
            coverage(y[stationary], qs[0.05][stationary], qs[0.95][stationary]), 4
        ),
        "median_width90_bps": round(float(np.median(qs[0.95][test] - qs[0.05][test])), 3),
    }
    if fair is not None:
        gbm["rmse_bps_test_vs_fair"] = round(rmse(qs[0.5][test] - fair[test]), 3)

    # regime-shift recovery (I9) on the 90% interval
    rec: dict[str, Any] = {}
    shock = np.nonzero(regime == "post_shock")[0]
    if len(shock):
        s_idx = int(np.searchsorted(np.nonzero(stream)[0], shock[0]))
        ys = y[stream]
        hit_s = (ys >= lo[stream, i90]) & (ys <= hi[stream, i90])
        hit_o = (ys >= onl.lo[:, i90]) & (ys <= onl.hi[:, i90])
        w = 200
        rec = {
            "shock_step": s_idx,
            "window": w,
            "static_recovery_steps": recovery_steps(hit_s, s_idx, 0.9, w, 0.03),
            "online_recovery_steps": recovery_steps(hit_o, s_idx, 0.9, w, 0.03),
            "drift_alarms_at_step": onl.alarms[:20],
            "rolling_static": np.convolve(hit_s, np.ones(w) / w, "valid")[::25].round(4).tolist(),
            "rolling_online": np.convolve(hit_o, np.ones(w) / w, "valid")[::25].round(4).tolist(),
        }

    rng2 = np.random.default_rng(1)
    samp = rng2.choice(np.nonzero(test)[0], size=min(600, int(test.sum())), replace=False)
    scatter = [
        {
            "L": round(float(pred.illiquidity[i]), 4),
            "width90": round(float(hi[i, i90] - lo[i, i90]), 3),
            "bucket": BUCKETS[int(pred.bucket[i])],
        }
        for i in np.sort(samp)
    ]
    hw90_ref = float(np.median(calib.q[pred.bucket[test], i90] * sgt))

    results = {
        "dataset": label,
        "regime_labelled": regime_labelled,
        "n_instruments": len(ins),
        "n_trades": len(tr),
        "n_test_trades": int(test.sum()),
        "quarantine": md.quarantine,
        "split": {k: str(np.datetime64(v, "D")) for k, v in sp.__dict__.items()},
        "timing_s": {
            "load": round(t_load, 3),
            "fit": round(t_fit, 3),
            "predict_all": round(t_pred, 3),
            "online_stream": round(t_online, 3),
        },
        "params": {
            "hbm_sigma": round(params.hbm.sigma, 3),
            "hbm_tau": {k: round(v, 3) for k, v in params.hbm.tau.items()},
            "hbm_outliers_trimmed": params.hbm.n_dropped_outliers,
            "carry": {
                "a": round(params.carry.a, 4),
                "kappa": params.carry.kappa,
                "v_idio": round(params.carry.v_idio, 2),
            },
            "aleatoric": [round(v, 4) for v in params.alea],
            "var_coef": [round(float(v), 4) for v in params.var_coef],
            "blend_scale": params.blend_scale,
            "conformal_q": calib.q.round(4).tolist(),
            "calib_n_per_bucket": calib.n_per_bucket.tolist(),
        },
        "point": point,
        "significance": sig_tests,
        "coverage": {"static": cov_static, "online": cov_online},
        "median_width_bps": widths,
        "scores": {
            "crps_bps": round(crps_from_quantiles(yt, mt, sgt, calib.signed_z), 4),
            "winkler90_bps": round(winkler(yt, lo[test, i90], hi[test, i90], 0.1), 4),
            "ece_stationary": round(ece, 4),
            "pit_hist": pit_h,
            "pit_chi2_p": round(pit_p, 4),
        },
        "reliability": rel,
        "width_vs_illiquidity": scatter,
        "recovery": rec,
        "gbm_comparison": gbm,
        "hw90_ref_bps": round(hw90_ref, 4),
        "online_final": {"inflation": round(onl.inflation_last, 4), "drift_active": onl.drift_active_last},
    }
    return EvalArtifacts(eng, md, st, pred, onl, results)


def invariant_summary(cfg: Config, res: dict[str, Any], holdout: dict[str, Any] | None) -> list[dict[str, Any]]:
    out = []
    # with labelled regimes, the finite-sample (static) guarantee is checked on the stationary window;
    # otherwise the shift-robust online calibrator is checked on the whole test window.
    st = res["coverage"]["static" if res.get("regime_labelled", True) else "online"]
    lv = [str(x) for x in cfg.calibration["levels"]]
    ok_overall = all(st["test_stationary"]["levels"][x]["ok"] for x in lv)
    ok_bucket = all(
        v["levels"][x]["ok"] is not False for k, v in st.items() if k.startswith("bucket:") and v["n"] >= 50 for x in lv
    )
    out.append({"id": "I3", "name": "coverage within tolerance (overall, stationary test)", "pass": ok_overall})
    out.append({"id": "I3b", "name": "coverage within tolerance per liquidity bucket (n>=50)", "pass": ok_bucket})
    if holdout:
        hs = holdout["coverage"]["static" if holdout.get("regime_labelled", True) else "online"]["test_stationary"][
            "levels"
        ]
        out.append({"id": "I3c", "name": "coverage on held-out seed", "pass": all(hs[x]["ok"] for x in lv)})
    rec = res.get("recovery", {})
    if rec:  # only when the data contain a labelled regime change
        steps = rec.get("online_recovery_steps")
        lim = cfg.invariants["recovery_steps"]
        out.append(
            {
                "id": "I9",
                "name": f"online coverage restored within {lim} steps after shock",
                "pass": steps is not None and steps <= lim,
                "steps": steps,
            }
        )
    w = res["median_width_bps"]
    seq = [w[f"bucket:{b}"]["0.9"] for b in BUCKETS if w[f"bucket:{b}"]["0.9"] is not None]
    out.append(
        {
            "id": "I4",
            "name": "median 90% width non-decreasing with illiquidity bucket",
            "pass": all(a <= b + 1e-9 for a, b in zip(seq, seq[1:], strict=False)),
        }
    )
    sig = res.get("significance", [])
    if sig:  # only when ground-truth fair values are available (synthetic data)
        out.append(
            {
                "id": "Q1",
                "name": "engine beats every baseline (DM p<0.05)",
                "pass": all(s["dm_stat"] > 0 and s["dm_p"] < 0.05 for s in sig),
            }
        )
    return out
