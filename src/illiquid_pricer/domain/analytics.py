"""Vectorised fixed-income analytics (the high-throughput core) + a scalar reference.

Conventions
-----------
* Coupon dates are generated backwards from maturity in whole months
  (12/f), each computed *from maturity* (no day-of-month drift), clipped to month end.
* Accrued interest: ACT/ACT (ICMA) = c/f * (val - prev) / (next - prev).
* Curve discounting: continuously compounded zero rate + z-spread, t in ACT/365F.
* Yield to maturity: street convention, compounded at coupon frequency, exponent = w + k
  where w is the fraction of the current coupon period remaining.
* Zero-coupon bonds (f = 0): single redemption, accrued = 0, yield annually compounded on ACT/365F.
All prices are per 100 face.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from dateutil.relativedelta import relativedelta

from .conventions import DAYS_PER_YEAR, FACE

EPOCH = np.datetime64("1970-01-01", "D")


def to_days(dates: object) -> np.ndarray:
    """Convert date-likes to int64 days since epoch."""
    a = np.asarray(dates, dtype="datetime64[D]")
    return (a - EPOCH).astype(np.int64)


@dataclass
class CashflowMatrix:
    """Padded (n_rows, n_cols) cash-flow representation; masked entries are zero."""

    times: np.ndarray  # years from valuation, ACT/365F
    amounts: np.ndarray  # cash amounts per 100 face
    periods: np.ndarray  # street-convention compounding exponents (w + k)
    mask: np.ndarray  # True where a real future cash flow exists
    accrued: np.ndarray  # (n_rows,)
    freq: np.ndarray  # (n_rows,)


def build_cashflows(
    coupon: np.ndarray, freq: np.ndarray, maturity_days: np.ndarray, val_days: np.ndarray
) -> CashflowMatrix:
    """Vectorised schedule construction for many (bond, valuation date) rows."""
    coupon = np.asarray(coupon, float)
    freq = np.asarray(freq, np.int64)
    mat = np.asarray(maturity_days, np.int64)
    val = np.asarray(val_days, np.int64)
    if np.any(mat <= val):
        raise ValueError("valuation date must be strictly before maturity")
    n = len(coupon)
    f_eff = np.where(freq == 0, 1, freq)
    step = 12 // f_eff
    years_left = (mat - val) / DAYS_PER_YEAR
    n_cols = int(np.ceil(np.max(years_left * f_eff))) + 2 if n else 1

    mat_dt = mat.astype("datetime64[D]")
    mat_month = mat_dt.astype("datetime64[M]")
    mat_dom = (mat_dt - mat_month.astype("datetime64[D]")).astype(np.int64)  # 0-based day of month
    k = np.arange(n_cols)
    months = mat_month[:, None] - (k[None, :] * step[:, None]).astype("timedelta64[M]")
    first = months.astype("datetime64[D]")
    dim = ((months + np.timedelta64(1, "M")).astype("datetime64[D]") - first).astype(np.int64)
    dates = (first - EPOCH).astype(np.int64) + np.minimum(mat_dom[:, None], dim - 1)

    future = dates > val[:, None]
    zero = freq == 0
    future[zero, 1:] = False
    n_future = future.sum(axis=1)
    rows = np.arange(n)
    nxt = dates[rows, np.maximum(n_future - 1, 0)]
    prev = dates[rows, np.minimum(n_future, n_cols - 1)]
    period_len = np.maximum(nxt - prev, 1)
    w = (nxt - val) / period_len

    cpn = np.where(zero, 0.0, FACE * coupon / f_eff)
    amounts = np.where(future, cpn[:, None], 0.0)
    amounts[:, 0] += FACE
    times = np.where(future, (dates - val[:, None]) / DAYS_PER_YEAR, 0.0)
    # exponent for flow k: number of periods from val; flows ordered k=0 (maturity) backwards
    idx_from_next = (n_future - 1)[:, None] - k[None, :]
    periods = np.where(future, w[:, None] + idx_from_next, 0.0)
    periods[zero, 0] = years_left[zero]
    accrued = np.where(zero, 0.0, cpn * (val - prev) / period_len)
    return CashflowMatrix(times, amounts, periods, future, accrued, freq)


def dirty_from_curve(cf: CashflowMatrix, zero_rates: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """zero_rates: (n, m) cont.-comp. zero rate at each cash-flow time; spread decimal (n,)."""
    disc = np.exp(-(zero_rates + np.asarray(spread, float)[:, None]) * cf.times)
    return np.sum(np.where(cf.mask, cf.amounts * disc, 0.0), axis=1)


def solve_z_spread(
    cf: CashflowMatrix, zero_rates: np.ndarray, dirty: np.ndarray, iters: int = 50, tol: float = 1e-12
) -> np.ndarray:
    """Vectorised Newton for z-spread (price is convex and strictly decreasing in spread)."""
    dirty = np.asarray(dirty, float)
    s = np.full(len(dirty), 0.02)
    base = np.where(cf.mask, cf.amounts * np.exp(-zero_rates * cf.times), 0.0)
    for _ in range(iters):
        e = np.exp(-s[:, None] * cf.times)
        p = np.sum(base * e, axis=1)
        dp = -np.sum(base * cf.times * e, axis=1)
        step = (p - dirty) / np.where(dp == 0, -1e-12, dp)
        s = np.clip(s - step, -0.5, 5.0)
        if np.max(np.abs(step)) < tol:
            break
    return s


def dirty_from_yield(cf: CashflowMatrix, y: np.ndarray) -> np.ndarray:
    f = np.where(cf.freq == 0, 1, cf.freq).astype(float)
    disc = (1 + np.asarray(y, float)[:, None] / f[:, None]) ** (-cf.periods)
    return np.sum(np.where(cf.mask, cf.amounts * disc, 0.0), axis=1)


def solve_ytm(cf: CashflowMatrix, dirty: np.ndarray, iters: int = 60, tol: float = 1e-13) -> np.ndarray:
    f = np.where(cf.freq == 0, 1, cf.freq).astype(float)[:, None]
    y = np.full(len(dirty), 0.08)
    for _ in range(iters):
        base = 1 + y[:, None] / f
        disc = base ** (-cf.periods)
        p = np.sum(np.where(cf.mask, cf.amounts * disc, 0.0), axis=1)
        dp = np.sum(np.where(cf.mask, -cf.amounts * cf.periods / f * disc / base, 0.0), axis=1)
        step = (p - dirty) / np.where(dp == 0, -1e-12, dp)
        y = np.clip(y - step, -0.9, 5.0)
        if np.max(np.abs(step)) < tol:
            break
    return y


def modified_duration(cf: CashflowMatrix, y: np.ndarray, h: float = 1e-6) -> np.ndarray:
    p = dirty_from_yield(cf, y)
    return -(dirty_from_yield(cf, y + h) - dirty_from_yield(cf, y - h)) / (2 * h * p)


# --------------------------------------------------------------------------------------
# Scalar reference implementation (independent code path, used for parity invariants)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FixedBond:
    coupon: float
    maturity: dt.date
    frequency: int = 2

    def _dates(self, val: dt.date) -> tuple[list[dt.date], dt.date]:
        if self.frequency == 0:
            return [self.maturity], val
        step, k = 12 // self.frequency, 0
        out: list[dt.date] = []
        while True:
            d = self.maturity - relativedelta(months=k * step)
            if d <= val:
                return list(reversed(out)), d
            out.append(d)
            k += 1

    def accrued(self, val: dt.date) -> float:
        if self.frequency == 0:
            return 0.0
        fut, prev = self._dates(val)
        return FACE * self.coupon / self.frequency * (val - prev).days / (fut[0] - prev).days

    def dirty_from_curve(self, zero: Callable[[float], float], val: dt.date, spread: float) -> float:
        fut, _ = self._dates(val)
        total = 0.0
        for d in fut:
            t = (d - val).days / DAYS_PER_YEAR
            amt = (FACE * self.coupon / self.frequency if self.frequency else 0.0) + (
                FACE if d == self.maturity else 0.0
            )
            total += amt * float(np.exp(-(zero(t) + spread) * t))
        return total

    def dirty_from_yield(self, y: float, val: dt.date) -> float:
        fut, prev = self._dates(val)
        if self.frequency == 0:
            return FACE / (1 + y) ** ((self.maturity - val).days / DAYS_PER_YEAR)
        f = self.frequency
        w = (fut[0] - val).days / (fut[0] - prev).days
        cpn = FACE * self.coupon / f
        return sum((cpn + (FACE if i == len(fut) - 1 else 0.0)) / (1 + y / f) ** (w + i) for i in range(len(fut)))
