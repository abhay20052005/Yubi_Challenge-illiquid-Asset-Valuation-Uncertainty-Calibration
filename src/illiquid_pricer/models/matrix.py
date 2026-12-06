"""Matrix (comparables) pricing.

For a target bond b at day t the pool is every other bond with an own trade in [t-W, t).
Distance on term-sheet features (weights in config):
    d^2 = w_r (dr)^2 + w_s 1[sector differs] + w_T (d log(1+T))^2 + w_c (d coupon%)^2 + w_sen 1[seniority differs]
Weight  w_j = exp(-d_j^2 / 2h^2) * exp(-age_j / tau_age) * 1/(1 + ba_j / ba_ref)
The estimate is the HBM prediction for b plus the weighted mean of comparables' latest HBM
residuals (an HBM-adjusted matrix price), using the top-k weights. Its variance is the weighted
dispersion of those residuals inflated by 1/n_eff, n_eff = (sum w)^2 / sum w^2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatrixResult:
    adj: np.ndarray  # weighted mean residual to add to the HBM estimate (bps)
    var: np.ndarray  # variance of that estimate (bps^2), inf if no comparables
    n_eff: np.ndarray  # effective number of comparables
    top_idx: np.ndarray  # (n, k) pool bond indices (-1 = none)
    top_w: np.ndarray  # (n, k) normalised weights
    top_d: np.ndarray  # (n, k) distances


def term_vectors(
    rating: np.ndarray, sector: np.ndarray, log_t: np.ndarray, coupon: np.ndarray, seniority: np.ndarray
) -> np.ndarray:
    return np.column_stack([rating, sector, log_t, coupon * 100.0, seniority]).astype(float)


def matrix_estimate(
    q_vec: np.ndarray,
    q_bond: np.ndarray,
    p_vec: np.ndarray,
    p_bond: np.ndarray,
    p_resid: np.ndarray,
    p_age: np.ndarray,
    p_ba: np.ndarray,
    weights: dict[str, float],
    bandwidth: float,
    age_tau: float,
    ba_ref: float,
    top_k: int,
) -> MatrixResult:
    nq, k = len(q_vec), top_k
    out_idx = np.full((nq, k), -1, np.int64)
    out_w = np.zeros((nq, k))
    out_d = np.full((nq, k), np.inf)
    if len(p_vec) == 0 or nq == 0:
        return MatrixResult(np.zeros(nq), np.full(nq, np.inf), np.zeros(nq), out_idx, out_w, out_d)
    d2 = (
        weights["rating"] * (q_vec[:, None, 0] - p_vec[None, :, 0]) ** 2
        + weights["sector"] * (q_vec[:, None, 1] != p_vec[None, :, 1])
        + weights["tenor"] * (q_vec[:, None, 2] - p_vec[None, :, 2]) ** 2
        + weights["coupon"] * (q_vec[:, None, 3] - p_vec[None, :, 3]) ** 2
        + weights["seniority"] * (q_vec[:, None, 4] != p_vec[None, :, 4])
    )
    w = np.exp(-d2 / (2 * bandwidth**2)) * np.exp(-p_age[None, :] / age_tau) / (1.0 + p_ba[None, :] / ba_ref)
    w = np.where(q_bond[:, None] == p_bond[None, :], 0.0, w)  # never use the bond itself
    kk = min(k, len(p_vec))
    # deterministic top-k: sort by (-weight, pool bond index) so ties never depend on input order
    order = np.lexsort((np.broadcast_to(p_bond, w.shape), -w), axis=1)[:, :kk]
    tw = np.take_along_axis(w, order, 1)
    td = np.sqrt(np.take_along_axis(d2, order, 1))
    tr = p_resid[order]
    sw = tw.sum(1)
    has = sw > 1e-12
    wn = np.where(has[:, None], tw / np.where(has, sw, 1.0)[:, None], 0.0)
    adj = np.sum(wn * tr, 1)
    disp = np.sum(wn * (tr - adj[:, None]) ** 2, 1)
    n_eff = np.where(has, 1.0 / np.maximum(np.sum(wn**2, 1), 1e-12), 0.0)
    var = np.where(has, disp + disp / np.maximum(n_eff, 1e-9) + 1.0, np.inf)
    out_idx[:, :kk] = np.where(tw > 1e-12, p_bond[order], -1)
    out_w[:, :kk] = wn
    out_d[:, :kk] = np.where(tw > 1e-12, td, np.inf)
    return MatrixResult(adj, var, n_eff, out_idx, out_w, out_d)
