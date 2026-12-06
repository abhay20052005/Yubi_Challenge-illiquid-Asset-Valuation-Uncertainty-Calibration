"""Valuation engine: fit (time-ordered, leakage-free), point-in-time state, prediction.

Point estimate for bond b at day t (information strictly before `info_day`):
    mu_model  = HBM(b,t) + m_sector(t) + u_issuer(t) + rho(Delta) e_last
    mu_matrix = HBM(b,t) + sum_j w_j r_j                    (HBM-adjusted comparables)
    mu        = (1 - w) mu_model + w mu_matrix,  w = min(w_max, V_model / (V_model + V_matrix))
Uncertainty scale (bps^2), every term non-negative and monotone in its driver:
    sigma^2 = c_a exp(g0 + g1 log ba_eff)        aleatoric (market noise)
            + c_e z'A^{-1}z + c_c s^2/(1+n_eff)   epistemic (model + comparable sparsity)
            + c_s v_idio (1 - rho(Delta)^2)       staleness
            + c_l s^2 L                            liquidity
c >= 0 by NNLS on a dedicated window; conformal calibration on the next window rescales it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from ..calibration.conformal import MondrianCalibrator
from ..config import Config
from ..domain.conventions import BUCKETS, LEVELS, SECTORS
from ..io.loader import MarketData, Trades
from ..models.carry import CarryParams, fit_carry
from ..models.hbm import HBMParams, HierarchicalSpreadModel, continuous_features
from ..models.matrix import matrix_estimate, term_vectors

BIG = 1 << 32
COMPONENTS = ("aleatoric", "epistemic", "staleness", "liquidity")


@dataclass(frozen=True)
class Split:
    train_end: int
    varfit_end: int
    calib_end: int


@dataclass(frozen=True)
class Params:
    hbm: HBMParams
    resid_scale: float
    carry: CarryParams
    alea: tuple[float, float]
    var_coef: np.ndarray  # (5,) NNLS weights
    calib: MondrianCalibrator | None
    split: Split
    levels: tuple[float, ...]
    blend_scale: float = 1.0
    ba_coef: tuple[float, ...] = (0.405, 0.0, 0.0, 0.0)  # log relative bid-ask model for untraded bonds


@dataclass(frozen=True)
class Prediction:
    bond: np.ndarray
    day: np.ndarray
    mu: np.ndarray
    mu_model: np.ndarray
    mu_matrix: np.ndarray
    hbm: np.ndarray
    blend_w: np.ndarray
    sigma: np.ndarray
    terms: np.ndarray  # (n, 5) raw variance terms
    components: np.ndarray  # (n, 4) bps^2, sums to sigma^2
    bucket: np.ndarray
    illiquidity: np.ndarray
    count_window: np.ndarray
    staleness_days: np.ndarray  # inf if never traded
    bid_ask_eff: np.ndarray
    n_eff_comps: np.ndarray
    comp_idx: np.ndarray
    comp_w: np.ndarray
    comp_d: np.ndarray

    def take(self, m: np.ndarray) -> Prediction:
        return Prediction(*(getattr(self, f)[m] for f in self.__dataclass_fields__))


def _ewma_grid(
    group: np.ndarray, dpos: np.ndarray, val: np.ndarray, n_groups: int, n_days: int, halflife: float
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative exponentially-weighted sums/counts; column p aggregates days <= p."""
    lam = 0.5 ** (1.0 / halflife)
    S = np.zeros((n_groups, n_days))
    C = np.zeros((n_groups, n_days))
    np.add.at(S, (group, dpos), val)
    np.add.at(C, (group, dpos), 1.0)
    for p in range(1, n_days):
        S[:, p] += lam * S[:, p - 1]
        C[:, p] += lam * C[:, p - 1]
    return S, C


class MarketState:
    """Immutable point-in-time view of a trade tape under fixed model parameters."""

    def __init__(
        self, md: MarketData, hbm: HBMParams, resid_scale: float, cfg: Config, carry: CarryParams | None = None
    ) -> None:
        self.md, self.cfg, self.hbm, self.scale = md, cfg, hbm, resid_scale
        ins, tr = md.instruments, md.trades
        cal = md.calendar
        self.n_days = len(cal)
        tpos = np.searchsorted(cal, tr.day)
        self.tpos = tpos
        win = cfg.model["residual_winsor_sigma"] * resid_scale
        mu1, _ = self._hbm(tr.bond, tr.day, with_var=False)
        raw1 = tr.spread_bps - mu1
        mi, ii = cfg.model["market_index"], cfg.model["issuer_dynamic"]
        self.mkt_k = mi["shrink_k"]
        self.sec_S, self.sec_C, m_sec = self._robust_market_grid(
            ins.sector[tr.bond], len(SECTORS), tpos, raw1, mi["halflife_days"], win, pool_global=True
        )
        self.glob_S, self.glob_C = self.sec_S.sum(0), self.sec_C.sum(0)
        self.rg_S, self.rg_C, m_rg = self._robust_market_grid(
            self._rgroup(tr.bond), 3, tpos, raw1 - m_sec, mi["halflife_days"], win, pool_global=False
        )
        m_tr = m_sec + m_rg
        self.r1 = np.clip(raw1, m_tr - win, m_tr + win)
        self.r2 = np.clip(self.r1 - m_tr, -win, win)
        n_iss = len(ins.issuer_ids)
        self.iss_S, self.iss_C = _ewma_grid(ins.issuer[tr.bond], tpos, self.r2, n_iss, self.n_days, ii["halflife_days"])
        self.iss_k = ii["shrink_k"]
        self.r3 = np.clip(self.r2 - self._issuer(ins.issuer[tr.bond], self._pos(tr.day)), -win, win)
        logba = np.log(tr.bid_ask)
        S, C = _ewma_grid(np.zeros(len(tr), np.int64), tpos, logba, 1, self.n_days, 10.0)
        self.ba_S, self.ba_C = S[0], C[0]
        self.ba_ref = float(np.log(cfg.model["liquidity"]["bidask_ref_bps"]))
        self.mkt_logba_tr = self._mkt_logba(self._pos(tr.day))
        # bond-major ordering for "last own trade before day" lookups
        self.key = tr.bond.astype(np.int64) * BIG + tr.day
        self.order = np.argsort(self.key, kind="stable")
        self.key_sorted = self.key[self.order]
        self.carry = carry

    def _rgroup(self, bond: np.ndarray) -> np.ndarray:
        r = self.md.instruments.rating[bond]
        return np.where(r <= 3, 0, np.where(r <= 6, 1, 2))

    def _robust_market_grid(
        self,
        sector: np.ndarray,
        n_s: int,
        tpos: np.ndarray,
        r: np.ndarray,
        halflife: float,
        win: float,
        pool_global: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sector EWMA index where each day's residuals are winsorised around the index as of the
        previous day (robust to fat-finger prints, yet free to follow genuine regime moves)."""
        lam = 0.5 ** (1.0 / halflife)
        D, k = self.n_days, self.mkt_k
        S, C = np.zeros((n_s, D)), np.zeros((n_s, D))
        m_tr = np.zeros(len(r))
        bounds = np.searchsorted(tpos, np.arange(D + 1))
        s_prev, c_prev = np.zeros(n_s), np.zeros(n_s)
        for p in range(D):
            lo, hi = bounds[p], bounds[p + 1]
            g = s_prev.sum() / (c_prev.sum() + k) if pool_global else 0.0
            idx = (s_prev + k * g) / (c_prev + k)
            if hi > lo:
                sec = sector[lo:hi]
                m_tr[lo:hi] = idx[sec]
                rc = np.clip(r[lo:hi], idx[sec] - win, idx[sec] + win)
                s_day = np.bincount(sec, rc, n_s).astype(float)
                c_day = np.bincount(sec, None, n_s).astype(float)
            else:
                s_day, c_day = np.zeros(n_s), np.zeros(n_s)
            s_prev, c_prev = lam * s_prev + s_day, lam * c_prev + c_day
            S[:, p], C[:, p] = s_prev, c_prev
        return S, C, m_tr

    # ---- grid lookups (column p = all information on days <= p) ----
    def _pos(self, info_day: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.md.calendar, info_day, side="left") - 1

    def _market(self, sector: np.ndarray, rgroup: np.ndarray, p: np.ndarray) -> np.ndarray:
        ok = p >= 0
        pc = np.maximum(p, 0)
        glob = np.where(ok, self.glob_S[pc] / (self.glob_C[pc] + self.mkt_k), 0.0)
        s = self.sec_S[sector, pc]
        c = self.sec_C[sector, pc]
        m_sec = (s + self.mkt_k * glob) / (c + self.mkt_k)
        m_rg = self.rg_S[rgroup, pc] / (self.rg_C[rgroup, pc] + self.mkt_k)
        return np.where(ok, m_sec + m_rg, 0.0)

    def _issuer(self, issuer: np.ndarray, p: np.ndarray) -> np.ndarray:
        ok = (p >= 0) & (issuer >= 0)
        pc, ic = np.maximum(p, 0), np.maximum(issuer, 0)
        return np.where(ok, self.iss_S[ic, pc] / (self.iss_C[ic, pc] + self.iss_k), 0.0)

    def _mkt_logba(self, p: np.ndarray) -> np.ndarray:
        pc = np.maximum(p, 0)
        k = 3.0
        return np.where(p >= 0, (self.ba_S[pc] + k * self.ba_ref) / (self.ba_C[pc] + k), self.ba_ref)

    def _hbm(
        self, bond: np.ndarray, day: np.ndarray, with_var: bool = True, override: dict[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        ins = self.md.instruments
        f = {
            "rating": ins.rating[bond],
            "sector": ins.sector[bond],
            "issuer": ins.issuer[bond],
            "coupon": ins.coupon[bond],
            "freq": ins.freq[bond],
            "seniority": ins.seniority[bond],
            "callable": ins.callable_[bond],
            "outstanding": ins.outstanding[bond],
            "maturity": ins.maturity_day[bond],
            "issue": ins.issue_day[bond],
        }
        if override:
            f.update(override)
        xc = continuous_features(
            f["rating"],
            (f["maturity"] - day) / 365.0,
            f["coupon"],
            f["freq"],
            f["seniority"],
            f["callable"],
            f["outstanding"],
            (day - f["issue"]) / 365.0,
        )
        return HierarchicalSpreadModel.predict(self.hbm, xc, f["sector"], f["rating"], f["issuer"], with_var)

    def last_trade(self, bond: np.ndarray, info_day: np.ndarray) -> np.ndarray:
        """Index (into trades) of each bond's last trade with day < info_day, or -1."""
        pos = np.searchsorted(self.key_sorted, bond.astype(np.int64) * BIG + info_day, side="left") - 1
        ok = pos >= 0
        cand = self.order[np.maximum(pos, 0)]
        ok &= self.md.trades.bond[cand] == bond
        return np.where(ok, cand, -1)

    def count_in_window(self, bond: np.ndarray, info_day: np.ndarray, window: int) -> np.ndarray:
        b = bond.astype(np.int64) * BIG
        hi = np.searchsorted(self.key_sorted, b + info_day, side="left")
        lo = np.searchsorted(self.key_sorted, b + info_day - window, side="left")
        return hi - lo


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class ValuationEngine:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.params: Params | None = None

    # ------------------------------------------------------------------ fit
    def split_days(self, md: MarketData) -> Split:
        cal, s = md.calendar, self.cfg.split
        n = len(cal)
        return Split(
            int(cal[int(s["train_end"] * n)]), int(cal[int(s["varfit_end"] * n)]), int(cal[int(s["calib_end"] * n)])
        )

    def fit(self, md: MarketData) -> Params:
        cfg, tr, ins = self.cfg, md.trades, md.instruments
        sp = self.split_days(md)
        train = tr.day < sp.train_end
        hcfg = cfg.model["hbm"]
        model = HierarchicalSpreadModel(hcfg["prior_sd_fixed"], hcfg["init_tau"], hcfg["outlier_mad_k"])
        b, d = tr.bond[train], tr.day[train]
        xc = continuous_features(
            ins.rating[b],
            (ins.maturity_day[b] - d) / 365.0,
            ins.coupon[b],
            ins.freq[b],
            ins.seniority[b],
            ins.callable_[b],
            ins.outstanding[b],
            (d - ins.issue_day[b]) / 365.0,
        )
        hbm = model.fit(xc, ins.sector[b], ins.rating[b], ins.issuer[b], tr.spread_bps[train], len(ins.issuer_ids))
        r1 = (
            tr.spread_bps[train]
            - HierarchicalSpreadModel.predict(hbm, xc, ins.sector[b], ins.rating[b], ins.issuer[b], with_var=False)[0]
        )
        scale = float(1.4826 * np.median(np.abs(r1 - np.median(r1))))

        st = MarketState(md, hbm, scale, cfg)
        # cross-sectional bid-ask model (used for bonds with no own quote history)
        tb = tr.bond[train]
        Xb = self._ba_design(ins.outstanding[tb], ins.rating[tb], (ins.maturity_day[tb] - tr.day[train]) / 365.0)
        ba_coef = tuple(
            float(c) for c in np.linalg.lstsq(Xb, np.log(tr.bid_ask[train]) - st.mkt_logba_tr[train], rcond=None)[0]
        )
        # carry decay from consecutive own trades inside the training window
        o = st.order
        same = (tr.bond[o][1:] == tr.bond[o][:-1]) & (tr.day[o][1:] < sp.train_end)
        prev_i, cur_i = o[:-1][same], o[1:][same]
        carry = fit_carry(
            st.r3[prev_i],
            st.r3[cur_i],
            (tr.day[cur_i] - tr.day[prev_i]).astype(float),
            list(cfg.model["carry"]["kappa_grid"]),
        )
        st.carry = carry

        # aleatoric noise model on training residuals: log r^2 = g0 + g1 log ba  (+1.27 bias fix)
        provisional = Params(
            hbm,
            scale,
            carry,
            (2 * np.log(max(scale, 1.0)), 0.0),
            np.ones(5),
            None,
            sp,
            tuple(cfg.calibration["levels"]),
            1.0,
            ba_coef,
        )  # type: ignore[arg-type]
        all_pred = self._predict(st, provisional, tr.bond, tr.day, tr.day)
        res = tr.spread_bps - all_pred.mu
        X = np.column_stack([np.ones(train.sum()), np.log(all_pred.bid_ask_eff[train])])
        g, *_ = np.linalg.lstsq(X, np.log(res[train] ** 2 + 1e-6) + 1.27, rcond=None)
        alea = (float(g[0]), float(max(g[1], 0.0)))

        # variance-component weights by NNLS on the dedicated varfit window
        provisional = Params(
            hbm,
            scale,
            carry,
            alea,
            np.ones(5),
            None,
            sp,
            provisional.levels,  # type: ignore[arg-type]
            1.0,
            ba_coef,
        )
        all_pred = self._predict(st, provisional, tr.bond, tr.day, tr.day)
        res = tr.spread_bps - all_pred.mu
        vf = (tr.day >= sp.train_end) & (tr.day < sp.varfit_end)
        cap = (cfg.model["residual_winsor_sigma"] * scale) ** 2
        # blend scale chosen on the varfit window (validation, never the test window)
        f_err = []
        grid = np.linspace(0.0, 1.0, 11)
        for gs in grid:
            mu_g = all_pred.mu_model + gs * all_pred.blend_w * (all_pred.mu_matrix - all_pred.mu_model)
            f_err.append(np.mean(np.minimum((tr.spread_bps[vf] - mu_g[vf]) ** 2, cap)))
        blend_scale = float(grid[int(np.argmin(f_err))])
        provisional = Params(
            hbm,
            scale,
            carry,
            alea,
            np.ones(5),
            None,
            sp,
            provisional.levels,  # type: ignore[arg-type]
            blend_scale,
            ba_coef,
        )
        all_pred = self._predict(st, provisional, tr.bond, tr.day, tr.day)
        res = tr.spread_bps - all_pred.mu
        coef, _ = nnls(all_pred.terms[vf], np.minimum(res[vf] ** 2, cap))
        coef = np.maximum(coef, 1e-3)

        # conformal calibration on the next, disjoint window
        cal_m = (tr.day >= sp.varfit_end) & (tr.day < sp.calib_end)
        sigma = np.sqrt(np.maximum(all_pred.terms @ coef, 1.0))
        calib = MondrianCalibrator.fit(
            tr.spread_bps[cal_m],
            all_pred.mu[cal_m],
            sigma[cal_m],
            all_pred.bucket[cal_m],
            tuple(cfg.calibration["levels"]),
            len(BUCKETS),
            cfg.calibration["mondrian_min_group"],
        )
        coef.setflags(write=False)
        self.params = Params(
            hbm, scale, carry, alea, coef, calib, sp, tuple(cfg.calibration["levels"]), blend_scale, ba_coef
        )
        return self.params

    @staticmethod
    def _ba_design(outstanding: np.ndarray, rating: np.ndarray, t_rem: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.ones(len(rating)), np.log(outstanding), rating.astype(float), np.log1p(np.maximum(t_rem, 0.0))]
        )

    # ------------------------------------------------------------------ predict
    def state(self, md: MarketData) -> MarketState:
        p = self._require()
        return MarketState(md, p.hbm, p.resid_scale, self.cfg, p.carry)

    def predict(
        self,
        st: MarketState,
        bond: np.ndarray,
        day: np.ndarray,
        info_day: np.ndarray,
        override: dict[str, np.ndarray] | None = None,
        liquidity_override: dict[str, np.ndarray] | None = None,
    ) -> Prediction:
        return self._predict(st, self._require(), bond, day, info_day, override, liquidity_override)

    @property
    def calibrator(self) -> MondrianCalibrator:
        calib = self._require().calib
        if calib is None:
            raise RuntimeError("engine is not calibrated")
        return calib

    def _require(self) -> Params:
        if self.params is None:
            raise RuntimeError("engine is not fitted")
        return self.params

    def _predict(
        self,
        st: MarketState,
        p: Params,
        bond: np.ndarray,
        day: np.ndarray,
        info_day: np.ndarray,
        override: dict[str, np.ndarray] | None = None,
        liq_over: dict[str, np.ndarray] | None = None,
    ) -> Prediction:
        cfg, ins, tr = self.cfg, st.md.instruments, st.md.trades
        lc, mc = cfg.model["liquidity"], cfg.model["matrix"]
        bond = np.asarray(bond, np.int64)
        day = np.asarray(day, np.int64)
        info_day = np.asarray(info_day, np.int64)
        n = len(bond)
        f = {
            "sector": ins.sector[bond],
            "issuer": ins.issuer[bond],
            "rating": ins.rating[bond],
            "coupon": ins.coupon[bond],
            "seniority": ins.seniority[bond],
            "maturity": ins.maturity_day[bond],
        }
        if override:
            f.update({k: v for k, v in override.items() if k in f})
        hbm_mu, epi = st._hbm(bond, day, True, override)
        pos = st._pos(info_day)
        rg = np.where(f["rating"] <= 3, 0, np.where(f["rating"] <= 6, 1, 2))
        m = st._market(f["sector"], rg, pos)
        u = st._issuer(f["issuer"], pos)
        last = st.last_trade(bond, info_day) if override is None or "own_trades" not in override else np.full(n, -1)
        has = last >= 0
        li = np.maximum(last, 0)
        delta = np.where(has, (info_day - tr.day[li]).astype(float), np.inf)
        count = st.count_in_window(bond, info_day, int(lc["count_window_days"]))
        count = np.where(has, count, 0)
        e_last = np.where(has, st.r3[li], 0.0)
        mkt_ba = st._mkt_logba(pos)
        outst = override["outstanding"] if override and "outstanding" in override else ins.outstanding[bond]
        ba_pred = self._ba_design(outst, f["rating"], (f["maturity"] - day) / 365.0) @ np.asarray(p.ba_coef)
        logba = np.where(has, mkt_ba + (np.log(tr.bid_ask[li]) - st.mkt_logba_tr[li]), mkt_ba + ba_pred)
        if liq_over:  # used by property tests / stress lab to vary one liquidity driver at a time
            delta = liq_over.get("staleness_days", delta)
            count = liq_over.get("count_window", count)
            logba = np.log(liq_over["bid_ask_bps"]) if "bid_ask_bps" in liq_over else logba
            has = np.isfinite(delta)
        rho = p.carry.rho(delta)
        mu_model = hbm_mu + m + u + rho * e_last
        days_term = np.where(
            np.isfinite(delta), np.log1p(np.nan_to_num(delta, posinf=0.0)), np.log1p(lc["never_traded_days"])
        )
        L = _sigmoid(
            lc["w0"]
            + lc["w_days"] * days_term
            - lc["w_count"] * np.log1p(count)
            + lc["w_bidask"] * (logba - np.log(lc["bidask_ref_bps"]))
        )
        edges = np.asarray(lc["bucket_edges"][:2])
        bucket = np.where(has, np.searchsorted(edges, L, side="right"), 3)

        # matrix pricing, grouped by information day
        adj = np.zeros(n)
        vmat = np.full(n, np.inf)
        neff = np.zeros(n)
        k = int(mc["top_k"])
        cidx, cw, cd = np.full((n, k), -1), np.zeros((n, k)), np.full((n, k), np.inf)
        all_b = np.arange(len(ins))
        tvec_all = term_vectors(ins.rating, ins.sector, np.zeros(len(ins)), ins.coupon, ins.seniority)
        for d_info in np.unique(info_day):
            rows = np.nonzero(info_day == d_info)[0]
            lt = st.last_trade(all_b, np.full(len(all_b), d_info))
            age = d_info - tr.day[np.maximum(lt, 0)]
            pool = (lt >= 0) & (age <= mc["window_days"])
            if liq_over and "n_comps" in liq_over:
                pool &= np.cumsum(pool) <= int(liq_over["n_comps"][rows[0]])
            pb = all_b[pool]
            pv = tvec_all[pool].copy()
            pv[:, 2] = np.log1p((ins.maturity_day[pb] - d_info) / 365.0)
            qv = term_vectors(
                f["rating"][rows],
                f["sector"][rows],
                np.log1p((f["maturity"][rows] - day[rows]) / 365.0),
                f["coupon"][rows],
                f["seniority"][rows],
            )
            res = matrix_estimate(
                qv,
                bond[rows],
                pv,
                pb,
                st.r1[lt[pool]],
                age[pool].astype(float),
                tr.bid_ask[lt[pool]],
                mc["weights"],
                mc["bandwidth"],
                mc["age_tau_days"],
                lc["bidask_ref_bps"],
                k,
            )
            adj[rows], vmat[rows], neff[rows] = res.adj, res.var, res.n_eff
            cidx[rows], cw[rows], cd[rows] = res.top_idx, res.top_w, res.top_d
        mu_matrix = hbm_mu + adj

        s2 = p.resid_scale**2
        terms = np.column_stack(
            [
                np.exp(p.alea[0] + p.alea[1] * logba),
                epi,
                s2 / (1.0 + neff),
                p.carry.v_idio * (1.0 - rho**2),
                s2 * L,
            ]
        )
        v_model = terms[:, 0] + terms[:, 1] + terms[:, 3]
        w = p.blend_scale * np.where(
            np.isfinite(vmat), np.minimum(mc["max_blend_weight"], v_model / (v_model + vmat)), 0.0
        )
        mu = (1 - w) * mu_model + w * mu_matrix
        comp_full = terms * p.var_coef
        sigma2 = np.maximum(comp_full.sum(1), 1.0)
        comps = np.column_stack([comp_full[:, 0], comp_full[:, 1] + comp_full[:, 2], comp_full[:, 3], comp_full[:, 4]])
        comps = comps * (sigma2 / np.maximum(comps.sum(1), 1e-12))[:, None]
        return Prediction(
            bond,
            day,
            mu,
            mu_model,
            mu_matrix,
            hbm_mu,
            w,
            np.sqrt(sigma2),
            terms,
            comps,
            bucket.astype(np.int64),
            L,
            count,
            delta,
            np.exp(logba),
            neff,
            cidx,
            cw,
            cd,
        )

    def intervals(self, pred: Prediction, inflation: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        return self.calibrator.intervals(pred.mu, pred.sigma, pred.bucket, inflation)


def subset_trades(tr: Trades, mask: np.ndarray) -> Trades:
    return tr.subset(mask)


__all__ = ["COMPONENTS", "LEVELS", "MarketState", "Params", "Prediction", "Split", "ValuationEngine"]
