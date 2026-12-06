"""Bayesian hierarchical linear model for credit spreads, with empirical-Bayes hyperparameters.

    y = x'beta + a_sector[s] + a_rating[r] + a_issuer[i] + eps,   eps ~ N(0, sigma^2)
    beta ~ N(0, prior_sd^2 I),  a_g ~ N(0, tau_g^2)   (g = sector, rating, issuer)

Conjugate Gaussian posterior over theta = [beta, a]:  A = Z'Z/sigma^2 + Lambda,  m = A^{-1} Z'y/sigma^2.
Posterior predictive for a new row z: N(z'm, z'A^{-1}z + sigma^2). The epistemic term z'A^{-1}z
grows when the issuer/rating cell has few observations (data sparsity) and equals tau_g^2 for an
unseen group. (sigma, tau_*) maximise the closed-form log marginal likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from ..domain.conventions import RATINGS, SECTORS, SENIORITIES


def continuous_features(
    rating: np.ndarray,
    t_rem: np.ndarray,
    coupon: np.ndarray,
    freq: np.ndarray,
    seniority: np.ndarray,
    callable_: np.ndarray,
    outstanding: np.ndarray,
    age: np.ndarray,
) -> np.ndarray:
    r = rating.astype(float)
    lt = np.log1p(np.maximum(t_rem, 0.0))
    return np.column_stack(
        [
            r,
            r**2,
            np.exp(0.33 * r),
            lt,
            lt * r,
            coupon * 100.0,
            (freq == 0).astype(float),
            (seniority == SENIORITIES.index("secured")).astype(float),
            (seniority == SENIORITIES.index("subordinated")).astype(float),
            callable_.astype(float),
            np.log(outstanding),
            np.minimum(age, 30.0),
        ]
    )


@dataclass(frozen=True)
class HBMParams:
    mean: np.ndarray  # posterior mean (p,)
    cov: np.ndarray  # posterior covariance A^{-1} (p, p)
    x_mu: np.ndarray
    x_sd: np.ndarray
    y_mu: float
    sigma: float
    tau: dict[str, float]
    n_issuers: int
    n_train: int
    n_dropped_outliers: int


class HierarchicalSpreadModel:
    def __init__(self, prior_sd_fixed: float, init_tau: dict[str, float], outlier_mad_k: float) -> None:
        self.prior_sd = prior_sd_fixed
        self.init_tau = init_tau
        self.k = outlier_mad_k
        self.params: HBMParams | None = None

    # design = [1, standardized continuous | one-hot sector | rating | issuer]
    def _design(
        self,
        xc: np.ndarray,
        sector: np.ndarray,
        rating: np.ndarray,
        issuer: np.ndarray,
        x_mu: np.ndarray,
        x_sd: np.ndarray,
        n_iss: int,
    ) -> np.ndarray:
        n = len(xc)
        z = np.zeros((n, 1 + xc.shape[1] + len(SECTORS) + len(RATINGS) + n_iss))
        z[:, 0] = 1.0
        q = 1 + xc.shape[1]
        z[:, 1:q] = (xc - x_mu) / x_sd
        rows = np.arange(n)
        z[rows, q + sector] = 1.0
        z[rows, q + len(SECTORS) + rating] = 1.0
        known = issuer >= 0
        z[rows[known], q + len(SECTORS) + len(RATINGS) + issuer[known]] = 1.0
        return z

    def _prior_prec(self, n_cont: int, n_iss: int, log_tau: np.ndarray) -> np.ndarray:
        ts, tr, ti = np.exp(log_tau)
        return np.concatenate(
            [
                np.full(1 + n_cont, 1 / self.prior_sd**2),
                np.full(len(SECTORS), 1 / ts**2),
                np.full(len(RATINGS), 1 / tr**2),
                np.full(n_iss, 1 / ti**2),
            ]
        )

    def fit(
        self, xc: np.ndarray, sector: np.ndarray, rating: np.ndarray, issuer: np.ndarray, y: np.ndarray, n_iss: int
    ) -> HBMParams:
        keep = np.ones(len(y), bool)
        dropped = 0
        for _ in range(2):  # robust pass: refit once after trimming gross outliers
            x_mu, x_sd = xc[keep].mean(0), xc[keep].std(0) + 1e-9
            Z = self._design(xc[keep], sector[keep], rating[keep], issuer[keep], x_mu, x_sd, n_iss)
            y_mu = float(np.mean(y[keep]))
            yc = y[keep] - y_mu
            ZtZ, Zty, yty, n = Z.T @ Z, Z.T @ yc, float(yc @ yc), len(yc)
            n_cont = xc.shape[1]

            def neg_log_ml(
                theta: np.ndarray,
                ZtZ: np.ndarray = ZtZ,
                Zty: np.ndarray = Zty,
                yty: float = yty,
                n: int = n,
                n_cont: int = n_cont,
            ) -> float:
                s2 = np.exp(2 * theta[0])
                lam = self._prior_prec(n_cont, n_iss, theta[1:])
                A = ZtZ / s2 + np.diag(lam)
                c, low = cho_factor(A)
                b = Zty / s2
                quad = b @ cho_solve((c, low), b)
                logdetA = 2 * np.sum(np.log(np.diag(c)))
                ll = (
                    -0.5 * n * np.log(2 * np.pi * s2)
                    - 0.5 * yty / s2
                    + 0.5 * quad
                    + 0.5 * np.sum(np.log(lam))
                    - 0.5 * logdetA
                )
                return float(-ll)

            t0 = np.log([np.std(yc) * 0.5, self.init_tau["sector"], self.init_tau["rating"], self.init_tau["issuer"]])
            res = minimize(neg_log_ml, t0, method="L-BFGS-B", bounds=[(np.log(0.5), np.log(500))] * 4)
            s2 = float(np.exp(2 * res.x[0]))
            lam = self._prior_prec(n_cont, n_iss, res.x[1:])
            A = ZtZ / s2 + np.diag(lam)
            cov = np.linalg.inv(A)
            cov = 0.5 * (cov + cov.T)
            mean = cov @ (Zty / s2)
            resid = y - (self._design(xc, sector, rating, issuer, x_mu, x_sd, n_iss) @ mean + y_mu)
            mad = 1.4826 * np.median(np.abs(resid[keep] - np.median(resid[keep])))
            new_keep = np.abs(resid) <= self.k * mad
            if np.array_equal(new_keep, keep):
                break
            dropped = int((~new_keep).sum())
            keep = new_keep
        tau = dict(zip(("sector", "rating", "issuer"), np.exp(res.x[1:]).tolist(), strict=True))
        for a in (mean, cov, x_mu, x_sd):
            a.setflags(write=False)
        self.params = HBMParams(mean, cov, x_mu, x_sd, y_mu, float(np.sqrt(s2)), tau, n_iss, int(keep.sum()), dropped)
        return self.params

    @staticmethod
    def predict(
        p: HBMParams, xc: np.ndarray, sector: np.ndarray, rating: np.ndarray, issuer: np.ndarray, with_var: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (posterior predictive mean, epistemic variance z'A^{-1}z [+ tau_issuer^2 if unseen])."""
        m = HierarchicalSpreadModel(1.0, {}, 1.0)
        Z = m._design(xc, sector, rating, issuer, p.x_mu, p.x_sd, p.n_issuers)
        mu = Z @ p.mean + p.y_mu
        if not with_var:
            return mu, np.zeros(len(mu))
        epi = np.einsum("ij,ij->i", Z @ p.cov, Z)
        epi = epi + np.where(issuer < 0, p.tau["issuer"] ** 2, 0.0)
        return mu, epi
