"""Scoring rules and statistical tests (all vectorised, numpy/scipy only)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e**2))) if len(e) else float("nan")


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else float("nan")


def binomial_ok(cov: float, nominal: float, n: int, tol_pts: float, z: float) -> bool:
    """|cov - nominal| within max(tol, z * binomial s.e.) -- a stated, sample-size-aware tolerance."""
    if n == 0:
        return True
    se = np.sqrt(nominal * (1 - nominal) / n)
    return bool(abs(cov - nominal) <= max(tol_pts / 100.0, z * se))


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    w = (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return float(np.mean(w))


def crps_from_quantiles(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, z_sorted: np.ndarray, n_q: int = 99) -> float:
    """CRPS of the conformal predictive distribution mu + sigma * Z, Z ~ empirical calibration z."""
    zq = np.quantile(z_sorted, (np.arange(n_q) + 0.5) / n_q)
    x = mu[:, None] + sigma[:, None] * zq[None, :]  # sorted ensemble per row
    m = n_q
    t1 = np.mean(np.abs(x - y[:, None]), axis=1)
    i = np.arange(1, m + 1)
    t2 = np.sum((2 * i - m - 1) * x, axis=1) / (m * m)
    return float(np.mean(t1 - t2))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, groups: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """DM test on group-averaged (daily) loss differential d = loss_a - loss_b, Newey-West HAC.
    Positive statistic => model b has lower loss. Returns (stat, two-sided p)."""
    _, inv = np.unique(groups, return_inverse=True)
    d = np.bincount(inv, loss_a - loss_b) / np.bincount(inv)
    T = len(d)
    if T < 10:
        return float("nan"), float("nan")
    dc = d - d.mean()
    v = np.dot(dc, dc) / T
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / T
    stat = d.mean() / np.sqrt(max(v, 1e-18) / T)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def block_bootstrap_rmse_diff(
    e_a: np.ndarray, e_b: np.ndarray, groups: np.ndarray, reps: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    """RMSE(a) - RMSE(b) with a 95% CI from a day-block bootstrap."""
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    sa, sb, n = np.bincount(inv, e_a**2, G), np.bincount(inv, e_b**2, G), np.bincount(inv, None, G)
    pt = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    draws = rng.integers(0, G, size=(reps, G))
    na = n[draws].sum(1)
    diffs = np.sqrt(sa[draws].sum(1) / na) - np.sqrt(sb[draws].sum(1) / na)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(pt), float(lo), float(hi)


def pit_histogram(u: np.ndarray, bins: int = 10) -> tuple[list[int], float]:
    h, _ = np.histogram(u, bins=bins, range=(0, 1))
    chi2 = stats.chisquare(h)
    return h.tolist(), float(chi2.pvalue)
