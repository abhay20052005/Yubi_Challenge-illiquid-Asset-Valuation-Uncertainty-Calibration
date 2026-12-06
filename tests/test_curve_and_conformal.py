"""Curve fitting, conformal guarantees, online recalibration and drift detection."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid_pricer.calibration.conformal import MondrianCalibrator, conformal_quantile
from illiquid_pricer.calibration.online import OnlineCalibrator, PageHinkley
from illiquid_pricer.domain.curve import CurveBook, NSSCurve

TEN = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30])


def test_nss_recovers_known_curve():
    true = NSSCurve(np.array([0.07, -0.008, 0.006, -0.004]), 1.6, 8.0)
    fit = NSSCurve.fit(TEN, true.zero_rate(TEN))
    assert np.max(np.abs(fit.zero_rate(TEN) - true.zero_rate(TEN))) < 1e-5  # < 0.1 bp
    df = fit.discount_factor(TEN)
    assert np.all((df > 0) & (df <= 1)) and np.all(np.diff(df) < 0)


def test_nss_needs_four_points():
    with pytest.raises(ValueError):
        NSSCurve.fit(TEN[:3], np.array([0.06, 0.061, 0.062]))


def test_curvebook_is_as_of_and_rejects_early_dates():
    z = np.tile(np.linspace(0.06, 0.07, len(TEN)), 2)
    book = CurveBook.from_quotes(np.repeat([100, 105], len(TEN)), np.tile(TEN, 2), z)
    assert book.index_asof(np.array([103]))[0] == 0
    with pytest.raises(ValueError):
        book.index_asof(np.array([99]))


def test_conformal_quantile_finite_sample_edge():
    assert conformal_quantile(np.arange(5.0), 0.05) == float("inf")  # too few points -> infinite, never falsely tight
    assert conformal_quantile(np.arange(1.0, 100.0), 0.1) == 90.0


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), level=st.sampled_from([0.5, 0.8, 0.9, 0.95]))
def test_split_conformal_marginal_coverage(seed, level):
    rng = np.random.default_rng(seed)
    n = 3000
    sig = rng.uniform(1, 5, 2 * n)
    y = rng.standard_t(3, 2 * n) * sig
    b = (sig > 3).astype(int)
    cal = MondrianCalibrator.fit(y[:n], np.zeros(n), sig[:n], b[:n], (level,), 2, 30)
    lo, hi = cal.intervals(np.zeros(n), sig[n:], b[n:])
    cov = np.mean((y[n:] >= lo[:, 0]) & (y[n:] <= hi[:, 0]))
    n_cal_bucket = min(np.bincount(b[:n]))
    se = np.sqrt(level * (1 - level) * (1 / n_cal_bucket + 1 / n))  # calibration draw + test draw
    assert abs(cov - level) < 4 * se


def test_mondrian_is_monotone_and_nested():
    rng = np.random.default_rng(0)
    y = rng.normal(size=4000) * np.repeat([3.0, 1.0, 2.0, 1.5], 1000)  # deliberately non-monotone raw scales
    b = np.repeat([0, 1, 2, 3], 1000)
    cal = MondrianCalibrator.fit(y, np.zeros(4000), np.ones(4000), b, (0.5, 0.8, 0.9, 0.95), 4, 30)
    assert np.all(np.diff(cal.q, axis=0) >= 0)  # less liquid never narrower (I4)
    assert np.all(np.diff(cal.q, axis=1) >= 0)  # nested levels (I2)


def test_aci_long_run_coverage_under_volatility_drift():
    rng = np.random.default_rng(1)
    oc = OnlineCalibrator((0.9,), 0.01, 400, 25.0, 0.02, 150, np.abs(rng.normal(size=400)))
    hits = []
    for t in range(6000):
        y = rng.normal() * (1 + 3 * (t > 2000))  # 4x volatility shift
        q = oc.quantiles(np.array([1.645]))
        hits.append(abs(y) <= q[0])
        oc.update(abs(y), q)
    assert abs(np.mean(hits[2500:]) - 0.9) < 0.03


def test_page_hinkley_detects_shift_but_not_noise():
    rng = np.random.default_rng(2)
    ph = PageHinkley(0.02, 25.0)
    assert not any(ph.update(float(rng.uniform() < 0.1)) for _ in range(3000))
    assert any(ph.update(float(rng.uniform() < 0.5)) for _ in range(500))
