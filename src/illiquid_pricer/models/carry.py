"""Staleness model: information in a bond's last own trade decays exponentially.

Bond-level residual (after HBM, market index and issuer adjustment) is modelled as a
discretely-observed OU process, so for consecutive own trades separated by Delta days:
    E[e_t | e_{t-Delta}] = a exp(-kappa Delta) e_{t-Delta}
a < 1 absorbs microstructure noise in the old print. kappa is chosen by grid search
(least squares), a in closed form. The persistent variance v_idio = a Var(e) is the part
of uncertainty that a fresh trade removes and staleness restores:  v_idio (1 - rho(Delta)^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CarryParams:
    a: float
    kappa: float
    v_idio: float
    n_pairs: int

    def rho(self, delta_days: np.ndarray) -> np.ndarray:
        d = np.asarray(delta_days, float)
        return np.where(np.isfinite(d), self.a * np.exp(-self.kappa * np.nan_to_num(d, nan=0.0)), 0.0)


def fit_carry(prev: np.ndarray, cur: np.ndarray, delta: np.ndarray, kappa_grid: list[float]) -> CarryParams:
    if len(prev) < 30:
        return CarryParams(0.0, 1.0, float(np.var(cur)) if len(cur) else 0.0, len(prev))
    best: tuple[float, float, float] | None = None
    for k in kappa_grid:
        x = prev * np.exp(-k * delta)
        a = float(np.clip((x @ cur) / max(x @ x, 1e-12), 0.0, 1.0))
        sse = float(np.sum((cur - a * x) ** 2))
        if best is None or sse < best[0]:
            best = (sse, a, k)
    assert best is not None
    _, a, k = best
    return CarryParams(a, k, a * float(np.var(np.concatenate([prev, cur]))), len(prev))
