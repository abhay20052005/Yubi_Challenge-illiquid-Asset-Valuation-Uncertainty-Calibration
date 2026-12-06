"""Online recalibration for distribution shift.

1. Adaptive Conformal Inference (Gibbs & Candes 2021) per level on a sliding window of recent
   normalised scores:  alpha_{t+1} = alpha_t + gamma (alpha - err_t).
   Guarantee: long-run average miss rate -> alpha for ANY sequence (no exchangeability needed).
2. Page-Hinkley drift detector on log(normalised score) (an upward shift in error magnitude; unlike the
   miss indicator it is not masked by ACI's own correction). On alarm the window is reset to
   post-alarm scores and the static interval is floored by the rolling one for `cooldown` steps,
   inflating intervals immediately after a regime change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .conformal import conformal_quantile


@dataclass
class PageHinkley:
    delta: float
    threshold: float
    mean: float = 0.0
    n: int = 0
    cum: float = 0.0
    min_cum: float = 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        if self.cum - self.min_cum > self.threshold:
            self.mean, self.n, self.cum, self.min_cum = 0.0, 0, 0.0, 0.0
            return True
        return False


@dataclass
class OnlineCalibrator:
    levels: tuple[float, ...]
    gamma: float
    window: int
    drift_threshold: float
    drift_delta: float
    cooldown: int
    warm_scores: np.ndarray
    alpha_t: np.ndarray = field(init=False)
    scores: list[float] = field(init=False)
    ph: PageHinkley = field(init=False)
    cool_left: int = 0
    alarms: list[int] = field(default_factory=list)
    step: int = 0

    def __post_init__(self) -> None:
        self.alpha_t = 1 - np.array(self.levels)
        self.scores = list(self.warm_scores[-self.window :])
        self.ph = PageHinkley(self.drift_delta, self.drift_threshold)

    def quantiles(self, static_q: np.ndarray) -> np.ndarray:
        s = np.asarray(self.scores[-self.window :])
        q = np.array([conformal_quantile(s, float(np.clip(a, 1e-3, 0.999))) for a in self.alpha_t])
        q = np.maximum.accumulate(q)
        if self.cool_left > 0:
            q = np.maximum(q, static_q)
        return q

    def update(self, score: float, half_widths_norm: np.ndarray) -> None:
        """score = |y-mu|/sigma (already divided by bucket scale); half_widths_norm = used q per level."""
        err = (score > half_widths_norm).astype(float)
        self.alpha_t = self.alpha_t + self.gamma * ((1 - np.array(self.levels)) - err)
        if self.ph.update(float(np.log(max(score, 1e-6)))):
            self.alarms.append(self.step)
            self.scores = self.scores[-max(20, self.window // 10) :]
            self.cool_left = self.cooldown
        self.cool_left = max(0, self.cool_left - 1)
        self.scores.append(score)
        self.step += 1
