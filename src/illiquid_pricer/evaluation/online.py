"""Stream calibration + test predictions in time order through the online calibrator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calibration.conformal import MondrianCalibrator
from ..calibration.online import OnlineCalibrator
from ..config import Config


@dataclass(frozen=True)
class OnlineResult:
    lo: np.ndarray
    hi: np.ndarray
    inflation_last: float
    alarms: list[int]
    drift_active_last: bool


def bucket_ratio(calib: MondrianCalibrator) -> np.ndarray:
    """(n_buckets, n_levels) multiplier of the pooled quantile that preserves bucket structure."""
    return calib.q / np.maximum(calib.q_pooled[None, :], 1e-9)


def run_online(
    cfg: Config, calib: MondrianCalibrator, y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, bucket: np.ndarray
) -> OnlineResult:
    oc = cfg.calibration["online"]
    ratio = bucket_ratio(calib)
    warm = calib.scores / ratio[calib.score_bucket, list(calib.levels).index(0.9) if 0.9 in calib.levels else -2]
    cal = OnlineCalibrator(
        calib.levels,
        oc["aci_gamma"],
        int(oc["window"]),
        oc["drift_threshold"],
        oc["drift_delta"],
        int(oc["cooldown"]),
        np.asarray(warm),
    )
    n, L = len(y), len(calib.levels)
    lo, hi = np.zeros((n, L)), np.zeros((n, L))
    i90 = list(calib.levels).index(0.9) if 0.9 in calib.levels else L - 2
    for t in range(n):
        q = cal.quantiles(calib.q_pooled)
        half = q * ratio[bucket[t]] * sigma[t]
        lo[t], hi[t] = mu[t] - half, mu[t] + half
        s = abs(y[t] - mu[t]) / sigma[t] / ratio[bucket[t], i90]
        cal.update(s, q * ratio[bucket[t]] / ratio[bucket[t], i90])
    qf = cal.quantiles(calib.q_pooled)
    return OnlineResult(lo, hi, float(qf[i90] / calib.q_pooled[i90]), cal.alarms, cal.cool_left > 0)
