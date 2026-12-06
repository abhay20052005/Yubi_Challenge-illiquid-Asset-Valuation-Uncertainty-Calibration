"""Valuation service: spread prediction -> prices, yields, nested intervals, decomposition, comparables.

The service object is immutable after construction (engine params, market state and calibrator are
frozen numpy arrays), so concurrent requests cannot interfere (I10).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..domain.analytics import build_cashflows, dirty_from_curve, modified_duration, solve_ytm, to_days
from ..domain.conventions import BUCKETS, RATING_TO_ORD, SECTOR_TO_ID, SENIORITY_TO_ID
from ..domain.errors import ValuationError
from ..io.loader import MarketData
from ..io.schemas import Instrument
from ..models.hbm import continuous_features
from .engine import COMPONENTS, MarketState, Prediction, ValuationEngine


@dataclass(frozen=True)
class Query:
    bond: int  # -1 for an ad-hoc instrument
    day: int
    override: dict[str, Any] | None = None


class ValuationService:
    def __init__(
        self,
        engine: ValuationEngine,
        md: MarketData,
        state: MarketState,
        online_inflation: float = 1.0,
        drift_active: bool = False,
        hw90_ref_bps: float = 30.0,
    ) -> None:
        self.engine, self.md, self.state = engine, md, state
        # rolling (online) recalibration factor; never narrows the static conformal interval
        self.inflation = max(1.0, online_inflation)
        self.drift_active = drift_active
        self.hw90_ref = hw90_ref_bps
        p = engine.params
        assert p is not None
        self.levels = p.levels
        # OOD reference: squared standardised distance quantile over the training design
        self.x_mu, self.x_sd = p.hbm.x_mu, p.hbm.x_sd
        self.ood_threshold = 0.0

    @property
    def as_of_day(self) -> int:
        return int(self.md.calendar[-1])

    def resolve(self, isin: str | None, instrument: Instrument | None, valuation_date: dt.date | None) -> Query:
        day = int(to_days(np.array([valuation_date]))[0]) if valuation_date else self.as_of_day
        if day < int(self.md.calendar[0]):
            raise ValuationError("DATE_BEFORE_DATA", "valuation_date precedes the first curve date")
        if isin is not None:
            try:
                b = int(self.md.instruments.index_of(np.array([isin]))[0])
            except KeyError as e:
                raise ValuationError("UNKNOWN_ISIN", f"unknown ISIN {isin}") from e
            if day >= int(self.md.instruments.maturity_day[b]):
                raise ValuationError("MATURED", "valuation_date is on/after maturity")
            return Query(b, day)
        if instrument is None:
            raise ValuationError("EMPTY_REQUEST", "provide isin or instrument")
        mat = int(to_days(np.array([instrument.maturity]))[0])
        if day >= mat:
            raise ValuationError("MATURED", "valuation_date is on/after maturity")
        ids = self.md.instruments.issuer_ids
        k = int(np.searchsorted(ids, instrument.issuer_id))
        issuer = k if k < len(ids) and ids[k] == instrument.issuer_id else -1
        ov = {
            "rating": np.array([RATING_TO_ORD[instrument.rating]]),
            "sector": np.array([SECTOR_TO_ID[instrument.sector]]),
            "issuer": np.array([issuer]),
            "coupon": np.array([instrument.coupon]),
            "freq": np.array([instrument.frequency]),
            "seniority": np.array([SENIORITY_TO_ID[instrument.seniority]]),
            "callable": np.array([instrument.callable]),
            "outstanding": np.array([instrument.outstanding_cr]),
            "maturity": np.array([mat]),
            "issue": to_days(np.array([instrument.issue_date])),
            "own_trades": np.array([0]),
        }
        return Query(-1, day, ov)

    def value(self, queries: list[Query], liq_over: dict[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
        if not queries:
            return []
        out: list[dict[str, Any]] = []
        adhoc = [q for q in queries if q.override is not None]
        known = [q for q in queries if q.override is None]
        results: dict[int, dict[str, Any]] = {}
        if known:
            b = np.array([q.bond for q in known], np.int64)
            d = np.array([q.day for q in known], np.int64)
            pred = self.engine.predict(self.state, b, d, d + 1, liquidity_override=liq_over)
            ins = self.md.instruments
            rows = self._price(pred, ins.coupon[b], ins.freq[b], ins.maturity_day[b], None)
            for q, r in zip(known, rows, strict=True):
                results[id(q)] = r
        for q in adhoc:
            ov = q.override or {}
            pred = self.engine.predict(self.state, np.array([0]), np.array([q.day]), np.array([q.day + 1]), override=ov)
            pred = Prediction(**{**pred.__dict__, "bond": np.array([-1])})
            xc = continuous_features(
                ov["rating"],
                (ov["maturity"] - q.day) / 365.0,
                ov["coupon"],
                ov["freq"],
                ov["seniority"],
                ov["callable"],
                ov["outstanding"],
                (q.day - ov["issue"]) / 365.0,
            )
            z = (xc - self.x_mu) / self.x_sd
            d2 = float(np.max(np.abs(z)))
            ood = d2 > 4.0
            infl = d2 / 4.0 if ood else 1.0
            results[id(q)] = self._price(
                pred,
                ov["coupon"],
                ov["freq"],
                ov["maturity"],
                {"ood": ood, "ood_max_abs_z": round(d2, 3), "inflation": infl},
            )[0]
        for q in queries:
            out.append(results[id(q)])
        return out

    def _price(
        self, pred: Prediction, coupon: np.ndarray, freq: np.ndarray, mat: np.ndarray, ood: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        infl = self.inflation * (ood["inflation"] if ood else 1.0)
        lo, hi = self.engine.intervals(pred, infl)
        n, L = lo.shape
        cf = build_cashflows(np.repeat(coupon, 1), freq, mat, pred.day)
        zr = self.md.curves.zero_rates(pred.day, cf.times)
        dirty = dirty_from_curve(cf, zr, pred.mu / 1e4)
        ytm = solve_ytm(cf, dirty)
        dur = modified_duration(cf, ytm)
        # price interval endpoints from spread endpoints (price strictly decreasing in spread)
        rep = np.repeat(np.arange(n), L)
        cfr = build_cashflows(coupon[rep], freq[rep], mat[rep], pred.day[rep])
        zrr = zr[rep]
        p_at_hi = dirty_from_curve(cfr, zrr, hi.ravel() / 1e4).reshape(n, L) - cf.accrued[:, None]
        p_at_lo = dirty_from_curve(cfr, zrr, lo.ravel() / 1e4).reshape(n, L) - cf.accrued[:, None]
        clean = dirty - cf.accrued
        ins = self.md.instruments
        res = []
        for i in range(n):
            hw90 = (
                float((hi[i, self.levels.index(0.9)] - lo[i, self.levels.index(0.9)]) / 2)
                if 0.9 in self.levels
                else float((hi[i, -1] - lo[i, -1]) / 2)
            )
            comps = []
            for j in range(pred.comp_idx.shape[1]):
                cj = int(pred.comp_idx[i, j])
                if cj < 0:
                    continue
                comps.append(
                    {
                        "isin": str(ins.isin[cj]),
                        "weight": round(float(pred.comp_w[i, j]), 4),
                        "distance": round(float(pred.comp_d[i, j]), 4),
                        "rating": int(ins.rating[cj]),
                        "sector": int(ins.sector[cj]),
                    }
                )
            var = pred.components[i]
            res.append(
                {
                    "isin": str(ins.isin[pred.bond[i]]) if pred.bond[i] >= 0 else None,
                    "valuation_date": str(np.datetime64(int(pred.day[i]), "D")),
                    "point": {
                        "spread_bps": round(float(pred.mu[i]), 4),
                        "clean_price": round(float(clean[i]), 6),
                        "dirty_price": round(float(dirty[i]), 6),
                        "accrued": round(float(cf.accrued[i]), 6),
                        "ytm": round(float(ytm[i]), 8),
                        "modified_duration": round(float(dur[i]), 6),
                    },
                    "intervals": [
                        {
                            "level": lv,
                            "spread_bps": [round(float(lo[i, k]), 4), round(float(hi[i, k]), 4)],
                            "clean_price": [round(float(p_at_hi[i, k]), 6), round(float(p_at_lo[i, k]), 6)],
                        }
                        for k, lv in enumerate(self.levels)
                    ],
                    "confidence_score": round(100.0 * self.hw90_ref / (self.hw90_ref + hw90), 2),
                    "uncertainty": {
                        "sigma_bps": round(float(pred.sigma[i]), 4),
                        "variance_bps2": {c: round(float(v), 4) for c, v in zip(COMPONENTS, var, strict=True)},
                        "share": {c: round(float(v / var.sum()), 4) for c, v in zip(COMPONENTS, var, strict=True)},
                    },
                    "components": {
                        "hbm_bps": round(float(pred.hbm[i]), 4),
                        "model_bps": round(float(pred.mu_model[i]), 4),
                        "matrix_bps": round(float(pred.mu_matrix[i]), 4),
                        "matrix_weight": round(float(pred.blend_w[i]), 4),
                    },
                    "liquidity": {
                        "bucket": BUCKETS[int(pred.bucket[i])],
                        "illiquidity_score": round(float(pred.illiquidity[i]), 4),
                        "trades_in_window": int(pred.count_window[i]),
                        "staleness_days": None
                        if not np.isfinite(pred.staleness_days[i])
                        else int(pred.staleness_days[i]),
                        "bid_ask_bps": round(float(pred.bid_ask_eff[i]), 3),
                        "n_eff_comparables": round(float(pred.n_eff_comps[i]), 3),
                    },
                    "comparables": comps,
                    "calibration": {
                        "method": "normalised Mondrian split conformal by liquidity bucket",
                        "guarantee": "approximate (out-of-distribution term sheet)"
                        if ood and ood["ood"]
                        else "finite-sample marginal coverage within bucket under exchangeability",
                        "drift_inflation": round(self.inflation, 4),
                        "ood": ood,
                    },
                }
            )
        return res
