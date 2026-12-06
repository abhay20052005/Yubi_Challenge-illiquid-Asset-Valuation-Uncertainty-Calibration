"""Nelson-Siegel-Svensson risk-free zero curve (continuously compounded), fitted per date."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def nss_loadings(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    t = np.maximum(np.asarray(t, float), 1e-6)
    x1, x2 = t / tau1, t / tau2
    e1, e2 = np.exp(-x1), np.exp(-x2)
    f1 = (1 - e1) / x1
    return np.stack([np.ones_like(t), f1, f1 - e1, (1 - e2) / x2 - e2], axis=-1)


@dataclass
class NSSCurve:
    beta: np.ndarray
    tau1: float
    tau2: float
    rmse_bps: float = 0.0

    def zero_rate(self, t: np.ndarray) -> np.ndarray:
        return nss_loadings(t, self.tau1, self.tau2) @ self.beta

    def discount_factor(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        return np.exp(-self.zero_rate(t) * t)

    @classmethod
    def fit(cls, tenors: np.ndarray, zeros: np.ndarray) -> NSSCurve:
        """Betas profiled out by OLS; log-taus by bounded nonlinear least squares, multi-start."""
        tenors, zeros = np.asarray(tenors, float), np.asarray(zeros, float)
        if len(tenors) < 4:
            raise ValueError("NSS needs at least 4 tenor points")

        def betas(taus: np.ndarray) -> np.ndarray:
            b, *_ = np.linalg.lstsq(nss_loadings(tenors, *taus), zeros, rcond=None)
            return b

        def resid(lt: np.ndarray) -> np.ndarray:
            taus = np.exp(lt)
            return nss_loadings(tenors, *taus) @ betas(taus) - zeros

        best = None
        for start in ((1.0, 5.0), (2.0, 10.0), (0.5, 3.0)):
            r = least_squares(resid, np.log(start), bounds=(np.log([0.05, 0.3]), np.log([10, 40])))
            if best is None or r.cost < best.cost:
                best = r
        assert best is not None
        taus = np.exp(best.x)
        rm = float(np.sqrt(np.mean(resid(best.x) ** 2)) * 1e4)
        return cls(betas(taus), float(taus[0]), float(taus[1]), rm)


class CurveBook:
    """As-of lookup of fitted NSS curves by day index."""

    def __init__(self, days: np.ndarray, params: np.ndarray, rmse_bps: np.ndarray) -> None:
        order = np.argsort(days)
        self.days = np.asarray(days, np.int64)[order]
        self.params = np.asarray(params, float)[order]  # (n_days, 6): b0..b3, tau1, tau2
        self.rmse_bps = np.asarray(rmse_bps, float)[order]

    @classmethod
    def from_quotes(cls, days: np.ndarray, tenors: np.ndarray, zeros: np.ndarray) -> CurveBook:
        ud = np.unique(days)
        params, rm = [], []
        for d in ud:
            m = days == d
            c = NSSCurve.fit(tenors[m], zeros[m])
            params.append([*c.beta, c.tau1, c.tau2])
            rm.append(c.rmse_bps)
        return cls(ud, np.array(params), np.array(rm))

    def index_asof(self, day: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.days, np.asarray(day, np.int64), side="right") - 1
        if np.any(i < 0):
            raise ValueError("no curve available on or before requested date")
        return i

    def zero_rates(self, day: np.ndarray, times: np.ndarray) -> np.ndarray:
        """times: (n, m) years; returns (n, m) zero rates using the curve as-of each row's day."""
        p = self.params[self.index_asof(day)]
        L = nss_loadings(times, p[:, 4:5], p[:, 5:6])
        return np.einsum("nmk,nk->nm", L, p[:, :4])

    def curve(self, day: int) -> NSSCurve:
        p = self.params[self.index_asof(np.array([day]))[0]]
        return NSSCurve(p[:4], float(p[4]), float(p[5]))
