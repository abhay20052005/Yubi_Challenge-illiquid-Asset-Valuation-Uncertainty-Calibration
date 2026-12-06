"""System invariants I1-I10 on the fitted engine (see SUBMISSION.md section 5)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid_pricer.config import resolve
from illiquid_pricer.evaluation.metrics import binomial_ok
from illiquid_pricer.io.generator import generate
from illiquid_pricer.io.loader import Trades, load_frames
from illiquid_pricer.pipeline import build_service
from illiquid_pricer.service.engine import ValuationEngine
from illiquid_pricer.service.stress import run_stress


@pytest.fixture(scope="module")
def fitted(cfg, small_md):
    e = ValuationEngine(cfg)
    e.fit(small_md)
    return e, e.state(small_md)


# ---------------- I1 determinism ----------------
def test_I1_generator_and_bundled_data_are_deterministic(cfg):
    m = generate(cfg, int(cfg.seed))
    bundled = pd.read_csv(resolve(cfg.data["sample_dir"]) / "trades.csv")
    regenerated = m.trades.copy()
    assert len(bundled) == len(regenerated)
    assert np.allclose(bundled["clean_price"], regenerated["clean_price"].round(4), atol=1e-9)


def test_I1_fit_and_predict_bit_identical(cfg, small_md, fitted):
    e1, s1 = fitted
    e2 = ValuationEngine(cfg)
    e2.fit(small_md)
    s2 = e2.state(small_md)
    tr = small_md.trades
    p1 = e1.predict(s1, tr.bond, tr.day, tr.day)
    p2 = e2.predict(s2, tr.bond, tr.day, tr.day)
    assert np.array_equal(p1.mu, p2.mu) and np.array_equal(p1.sigma, p2.sigma)
    assert np.array_equal(e1.params.calib.q, e2.params.calib.q)


# ---------------- I2 validity ----------------
def test_I2_intervals_valid_nested_finite(sample_art):
    p = sample_art.pred
    lo, hi = sample_art.engine.intervals(p)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(lo <= p.mu[:, None]) and np.all(p.mu[:, None] <= hi)
    assert np.all(np.diff(lo, axis=1) <= 1e-12) and np.all(np.diff(hi, axis=1) >= -1e-12)
    assert np.allclose(p.components.sum(1), p.sigma**2)  # decomposition sums exactly


def test_I2_prices_positive_and_price_intervals_ordered(sample_art):
    svc = build_service(sample_art)
    isins = sample_art.md.instruments.isin[:150]
    for r in svc.value([svc.resolve(str(i), None, None) for i in isins]):
        assert r["point"]["clean_price"] > 0
        prev = None
        for iv in r["intervals"]:
            lo, hi = iv["clean_price"]
            assert 0 < lo <= r["point"]["clean_price"] <= hi
            if prev:
                assert lo <= prev[0] and hi >= prev[1]
            prev = (lo, hi)


# ---------------- I3 coverage ----------------
def test_I3_coverage_overall_and_per_bucket(cfg, sample_art):
    cov = sample_art.results["coverage"]["static"]
    tol, z = cfg.invariants["coverage_tol_pts"], cfg.invariants["coverage_z"]
    for key, row in cov.items():
        if key == "test_stationary" or (key.startswith("bucket:") and row["n"] >= 50):
            for lv, v in row["levels"].items():
                assert binomial_ok(v["coverage"], float(lv), row["n"], tol, z), (key, lv, v)


def test_I3_holdout_seed_coverage(cfg):
    from illiquid_pricer.evaluation.runner import evaluate

    r = evaluate(cfg, resolve(cfg.data["holdout_dir"]), "holdout").results
    row = r["coverage"]["static"]["test_stationary"]
    for lv, v in row["levels"].items():
        assert binomial_ok(
            v["coverage"], float(lv), row["n"], cfg.invariants["coverage_tol_pts"], cfg.invariants["coverage_z"]
        )


# ---------------- I4 monotone uncertainty ----------------
@settings(max_examples=40, deadline=None)
@given(
    stale=st.floats(0, 2000),
    d_stale=st.floats(0.5, 500),
    count=st.integers(0, 40),
    d_count=st.integers(1, 20),
    ba=st.floats(2, 200),
    d_ba=st.floats(0.5, 100),
    ncomp=st.integers(1, 40),
    d_ncomp=st.integers(1, 20),
)
def test_I4_width_monotone_in_each_illiquidity_driver(
    sample_art, stale, d_stale, count, d_count, ba, d_ba, ncomp, d_ncomp
):
    eng, st_ = sample_art.engine, sample_art.state
    day = int(sample_art.md.calendar[-1])
    b = np.zeros(2, np.int64)
    d = np.full(2, day)

    def width(**kw):
        base = {
            "staleness_days": np.full(2, stale),
            "count_window": np.full(2, count),
            "bid_ask_bps": np.full(2, ba),
            "n_comps": np.full(2, ncomp),
        }
        base.update({k: np.array(v) for k, v in kw.items()})
        p = eng.predict(st_, b, d, d + 1, liquidity_override=base)
        lo, hi = eng.intervals(p)
        return hi[:, 2] - lo[:, 2]

    w = width(staleness_days=[stale, stale + d_stale])
    assert w[1] >= w[0] - 1e-9
    w = width(count_window=[count + d_count, count])
    assert w[1] >= w[0] - 1e-9
    w = width(bid_ask_bps=[ba, ba + d_ba])
    assert w[1] >= w[0] - 1e-9
    w = width(n_comps=[ncomp + d_ncomp, ncomp])
    assert w[1] >= w[0] - 1e-9


# ---------------- I6 leakage freedom ----------------
def test_I6_labels_after_train_do_not_change_fit(cfg, small_md):
    e1 = ValuationEngine(cfg)
    p1 = e1.fit(small_md)
    tr = small_md.trades
    late = tr.day >= p1.split.calib_end
    noisy = Trades(
        tr.trade_id,
        tr.day,
        tr.bond,
        tr.clean_price,
        tr.size,
        tr.bid_ask,
        np.where(late, tr.spread_bps + 500.0, tr.spread_bps),
    )
    e2 = ValuationEngine(cfg)
    p2 = e2.fit(small_md.with_trades(noisy))
    assert np.array_equal(p1.hbm.mean, p2.hbm.mean) and p1.carry == p2.carry
    assert np.array_equal(p1.var_coef, p2.var_coef) and np.array_equal(p1.calib.q, p2.calib.q)


def test_I6_prediction_uses_only_past_trades(fitted, small_md):
    e, st_ = fitted
    tr = small_md.trades
    cut = int(small_md.calendar[int(0.8 * len(small_md.calendar))])
    q = tr.day == cut
    full = e.predict(st_, tr.bond[q], tr.day[q], tr.day[q])
    trunc_md = small_md.with_trades(tr.subset(tr.day < cut))
    st2 = e.state(trunc_md)
    part = e.predict(st2, tr.bond[q], tr.day[q], tr.day[q])
    assert np.allclose(full.mu, part.mu, atol=1e-9) and np.allclose(full.sigma, part.sigma, atol=1e-9)


# ---------------- I7 permutation ----------------
def test_I7_permuted_inputs_give_identical_predictions(cfg, small_market, fitted):
    m = small_market
    md_b = load_frames(m.instruments.sample(frac=1, random_state=9), m.trades.sample(frac=1, random_state=8), m.curve)
    e, st_ = fitted
    e2 = ValuationEngine(cfg)
    e2.fit(md_b)
    st2 = e2.state(md_b)
    tr = md_b.trades
    a = e.predict(st_, tr.bond, tr.day, tr.day)
    b = e2.predict(st2, tr.bond, tr.day, tr.day)
    assert np.array_equal(a.mu, b.mu) and np.array_equal(a.sigma, b.sigma)


# ---------------- I8 graceful degradation ----------------
def test_I8_degenerate_information_gives_wide_valid_intervals(sample_art):
    eng, st_ = sample_art.engine, sample_art.state
    day = int(sample_art.md.calendar[-1])
    liquid_w = np.median(
        (lambda lo_hi: lo_hi[1][:, 2] - lo_hi[1 - 1][:, 2])(eng.intervals(sample_art.pred))[sample_art.pred.bucket == 0]
    )
    cases = {
        "zero_own_trades": {"staleness_days": np.array([np.inf])},
        "zero_comparables": {"n_comps": np.array([0])},
        "single_comparable": {"n_comps": np.array([1])},
        "all_stale": {"staleness_days": np.array([5000.0]), "count_window": np.array([0]), "n_comps": np.array([0])},
    }
    for name, ov in cases.items():
        p = eng.predict(st_, np.array([0]), np.array([day]), np.array([day + 1]), liquidity_override=ov)
        lo, hi = eng.intervals(p)
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)), name
        assert hi[0, 2] - lo[0, 2] >= liquid_w * 0.9, name


def test_I8_extreme_outliers_do_not_break_fit(cfg, small_market):
    m = small_market
    t = m.trades.copy()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(t), 60, replace=False)
    t.loc[idx, "clean_price"] = t.loc[idx, "clean_price"] * rng.choice([0.6, 1.4], 60)
    md = load_frames(m.instruments, t, m.curve)
    e = ValuationEngine(cfg)
    p = e.fit(md)
    pred = e.predict(e.state(md), md.trades.bond, md.trades.day, md.trades.day)
    lo, hi = e.intervals(pred)
    assert np.all(np.isfinite(pred.mu)) and np.all(hi > lo)
    assert p.hbm.n_dropped_outliers > 0


def test_I8_adhoc_new_issuer_is_valid_and_ood_widens(sample_art):
    from illiquid_pricer.io.schemas import Instrument

    svc = build_service(sample_art)
    base = dict(
        isin="NEW1",
        issuer_id="BRANDNEW",
        sector="Realty",
        rating="BBB-",
        coupon=0.12,
        frequency=4,
        issue_date="2025-01-01",
        maturity="2032-01-01",
        outstanding_cr=50.0,
        seniority="subordinated",
    )
    r = svc.value([svc.resolve(None, Instrument(**base), None)])[0]
    assert r["liquidity"]["bucket"] == "never_traded" and r["point"]["clean_price"] > 0
    weird = svc.value([svc.resolve(None, Instrument(**{**base, "outstanding_cr": 900000.0, "coupon": 0.45}), None)])[0]
    assert weird["calibration"]["ood"]["ood"] is True
    assert "approximate" in weird["calibration"]["guarantee"]


# ---------------- I9 regime shift ----------------
def test_I9_online_recalibration_restores_coverage(cfg, sample_art):
    rec = sample_art.results["recovery"]
    assert rec["online_recovery_steps"] is not None
    assert rec["online_recovery_steps"] <= cfg.invariants["recovery_steps"]
    onl = sample_art.results["coverage"]["online"]
    assert onl["regime:post_shock"]["levels"]["0.9"]["coverage"] >= 0.87


def test_I9_drift_detector_fires_after_shock_and_not_before(sample_art):
    rec = sample_art.results["recovery"]
    alarms, shock = rec["drift_alarms_at_step"], rec["shock_step"]
    assert alarms, "drift detector never fired"
    assert all(a >= shock for a in alarms), "false alarm before the regime change"
    assert alarms[0] - shock <= 100


def test_I9_injected_stress_shock_recovers(cfg, sample_art):
    r = run_stress(sample_art.engine, sample_art.md, cfg, 250.0, ["NBFC", "Realty"], 0.5, 0, None)["summary"]
    assert r["coverage90_after"]["online"] >= 0.87 > r["coverage90_after"]["static"]
    assert (
        r["recovery_steps"]["online"] is not None and r["recovery_steps"]["online"] <= cfg.invariants["recovery_steps"]
    )


# ---------------- I10 concurrency ----------------
def test_I10_concurrent_identical_requests_identical_and_state_immutable(sample_art):
    svc = build_service(sample_art)
    isin = str(sample_art.md.instruments.isin[7])
    with ThreadPoolExecutor(16) as ex:
        outs = list(ex.map(lambda _: svc.value([svc.resolve(isin, None, None)])[0], range(64)))
    assert all(o == outs[0] for o in outs)
    p = sample_art.engine.params
    for arr in (p.hbm.mean, p.hbm.cov, p.var_coef, p.calib.q, sample_art.md.trades.spread_bps):
        with pytest.raises(ValueError):
            arr[0] = 0.0
