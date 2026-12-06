"""Normalised, Mondrian (liquidity-bucket) split conformal prediction.

Score on calibration point i:  s_i = |y_i - mu_i| / sigma_i   (sigma = model uncertainty scale)
Bucket quantile:  q_g(alpha) = s_(ceil((n_g + 1)(1 - alpha)))  within bucket g
Interval:  mu +/- q_g(alpha) sigma.
Guarantee (exchangeability within bucket): P(y in C(x) | g) >= 1 - alpha, finite-sample.
Monotone repair: buckets are ordered liquid -> never_traded and q is replaced by its running
maximum along that order, so a less liquid bucket is never narrower (I4). This only widens
intervals, so the coverage guarantee is preserved. Levels share the same scores, so intervals
are nested by construction (I2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


@dataclass(frozen=True)
class MondrianCalibrator:
    levels: tuple[float, ...]
    q: np.ndarray  # (n_buckets, n_levels)
    n_per_bucket: np.ndarray
    signed_z: np.ndarray  # calibration (y - mu)/sigma, for predictive distribution / PIT / CRPS
    scores: np.ndarray  # |z| per calibration point
    score_bucket: np.ndarray
    q_pooled: np.ndarray  # (n_levels,)

    @classmethod
    def fit(
        cls,
        y: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        bucket: np.ndarray,
        levels: tuple[float, ...],
        n_buckets: int,
        min_group: int,
    ) -> MondrianCalibrator:
        z = (y - mu) / sigma
        s = np.abs(z)
        pooled = np.array([conformal_quantile(s, 1 - lv) for lv in levels])
        q = np.zeros((n_buckets, len(levels)))
        n_g = np.zeros(n_buckets, np.int64)
        for g in range(n_buckets):
            m = bucket == g
            n_g[g] = int(m.sum())
            q[g] = [conformal_quantile(s[m], 1 - lv) for lv in levels] if n_g[g] >= min_group else pooled
        q = np.maximum.accumulate(q, axis=0)  # monotone in illiquidity
        q = np.maximum.accumulate(q, axis=1)  # nested across levels
        for a in (q, n_g, z, s, bucket, pooled):
            a.setflags(write=False)
        return cls(tuple(levels), q, n_g, np.sort(z), s, np.asarray(bucket), pooled)

    def q_at(self, level: float, n_buckets: int, min_group: int) -> np.ndarray:
        """Monotone-repaired bucket quantiles at an arbitrary level (reliability curves)."""
        pooled = conformal_quantile(self.scores, 1 - level)
        q = np.array(
            [
                conformal_quantile(self.scores[self.score_bucket == g], 1 - level)
                if np.sum(self.score_bucket == g) >= min_group
                else pooled
                for g in range(n_buckets)
            ]
        )
        return np.maximum.accumulate(q)

    def intervals(
        self, mu: np.ndarray, sigma: np.ndarray, bucket: np.ndarray, inflation: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns lower, upper with shape (n, n_levels)."""
        half = self.q[bucket] * (np.asarray(sigma, float) * inflation)[:, None]
        return mu[:, None] - half, mu[:, None] + half

    def pit(self, y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        z = (y - mu) / sigma
        return (np.searchsorted(self.signed_z, z, side="right") + 0.5) / (len(self.signed_z) + 1)
