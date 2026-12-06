"""Unit + property tests for bond analytics (I5 price/yield/spread consistency, I2 positivity)."""

import datetime as dt

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid_pricer.domain.analytics import (
    FixedBond,
    build_cashflows,
    dirty_from_curve,
    dirty_from_yield,
    solve_ytm,
    solve_z_spread,
    to_days,
)

V = dt.date(2025, 3, 31)


def cf1(coupon, freq, mat, val=V):
    return build_cashflows(np.array([coupon]), np.array([freq]), to_days(np.array([mat])), to_days(np.array([val])))


def test_par_bond_on_coupon_date_prices_at_par():
    c = cf1(0.08, 2, dt.date(2030, 3, 31))
    assert dirty_from_yield(c, np.array([0.08]))[0] == pytest.approx(100.0, abs=1e-10)
    assert c.accrued[0] == pytest.approx(0.0, abs=1e-12)


def test_zero_coupon_bond():
    c = cf1(0.0, 0, dt.date(2030, 3, 31))
    t = (dt.date(2030, 3, 31) - V).days / 365
    assert dirty_from_yield(c, np.array([0.07]))[0] == pytest.approx(100 / 1.07**t, rel=1e-12)
    assert c.accrued[0] == 0.0


def test_valuation_on_or_after_maturity_rejected():
    with pytest.raises(ValueError):
        cf1(0.08, 2, V)


def test_month_end_schedule_has_no_day_drift():
    """31-Aug maturity: coupons must fall on 28/29-Feb and 31-Aug every year (no drift to the 28th)."""
    val = dt.date(2025, 9, 1)
    c = cf1(0.08, 2, dt.date(2030, 8, 31), val)
    pay = [val + dt.timedelta(days=int(round(t * 365))) for t in c.times[0][c.mask[0]]]
    assert all((d.month, d.day) in {(8, 31), (2, 28), (2, 29)} for d in pay)
    b = FixedBond(0.08, dt.date(2030, 8, 31), 2)
    assert c.accrued[0] == pytest.approx(b.accrued(val), rel=1e-12)


dates = st.dates(min_value=dt.date(2025, 1, 1), max_value=dt.date(2025, 12, 31))


@settings(max_examples=60, deadline=None)
@given(
    coupon=st.floats(0.0, 0.2),
    freq=st.sampled_from([1, 2, 4, 12]),
    years=st.integers(1, 30),
    day=st.integers(1, 31),
    val=dates,
    y=st.floats(0.0, 0.3),
)
def test_vectorised_matches_scalar_reference(coupon, freq, years, day, val, y):
    """Exact numerical parity between independent scalar and vectorised code paths."""
    import calendar

    yy, mm = val.year + years, 1 + (val.month % 12)
    m = dt.date(yy, mm, min(day, calendar.monthrange(yy, mm)[1]))  # includes month-end maturities
    b = FixedBond(coupon, m, freq)
    c = cf1(coupon, freq, m, val)
    assert c.accrued[0] == pytest.approx(b.accrued(val), rel=1e-12, abs=1e-12)
    assert dirty_from_yield(c, np.array([y]))[0] == pytest.approx(b.dirty_from_yield(y, val), rel=1e-11)
    zr = lambda t: 0.065 + 0.001 * t  # noqa: E731
    z = 0.065 + 0.001 * c.times
    assert dirty_from_curve(c, z, np.array([0.015]))[0] == pytest.approx(b.dirty_from_curve(zr, val, 0.015), rel=1e-11)


@settings(max_examples=80, deadline=None)
@given(
    coupon=st.floats(0.0, 0.2),
    freq=st.sampled_from([0, 1, 2, 4, 12]),
    years=st.integers(1, 30),
    y=st.floats(-0.02, 0.4),
    s=st.floats(-0.03, 0.4),
)
def test_round_trips_and_monotonicity(coupon, freq, years, y, s):
    coupon = 0.0 if freq == 0 else coupon
    c = cf1(coupon, freq, dt.date(2025 + years, 6, 15))
    p = dirty_from_yield(c, np.array([y]))
    assert p[0] > 0 and np.isfinite(p[0])
    assert solve_ytm(c, p)[0] == pytest.approx(y, abs=1e-9)
    z = np.full_like(c.times, 0.06)
    pz = dirty_from_curve(c, z, np.array([s]))
    assert solve_z_spread(c, z, pz)[0] == pytest.approx(s, abs=1e-9)
    # higher yield / spread => strictly lower price
    assert dirty_from_yield(c, np.array([y + 1e-3]))[0] < p[0]
    assert dirty_from_curve(c, z, np.array([s + 1e-3]))[0] < pz[0]


def test_prices_positive_for_extreme_spreads():
    c = cf1(0.09, 2, dt.date(2045, 1, 1))
    p = dirty_from_curve(c, np.full_like(c.times, 0.07), np.array([5.0]))
    assert p[0] > 0 and np.isfinite(p[0])
