"""Seeded synthetic market with a KNOWN latent fair-value process.

Fair spread (bps) of bond b on day t:
    s*(b,t) = c0 exp(k r) + sector_prem + term(T_rem) (1 + 0.12 r) + seniority + size + call
              + u_issuer + beta_r F_t + G_{sector,t} + e_{b,t} + shock terms
F (market) and G (sector) are AR(1); e is a bond-level OU process.
Trades arrive as Bernoulli draws with liquidity-dependent intensity, are printed at
s* + microstructure noise (Student-t, scale grows with bid-ask), and a small share are
fat-finger prints. A widening shock and a liquidity crunch are injected (config-driven).
The engine never sees s*; it is written to truth files for evaluation only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..domain.analytics import build_cashflows, dirty_from_curve, to_days
from ..domain.conventions import RATINGS, SECTORS, SENIORITIES
from ..domain.curve import nss_loadings

TENORS_GSEC = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30], float)
SECTOR_PREM = {
    "PSU": -15.0,
    "Bank": 0.0,
    "NBFC": 35.0,
    "Infra": 25.0,
    "Manufacturing": 10.0,
    "Realty": 70.0,
    "Telecom": 40.0,
    "Power": 20.0,
}
SENIORITY_PREM = {"secured": -20.0, "unsecured": 0.0, "subordinated": 60.0}


@dataclass
class SyntheticMarket:
    instruments: pd.DataFrame
    trades: pd.DataFrame
    curve: pd.DataFrame
    truth_trades: pd.DataFrame
    truth_grid: pd.DataFrame
    regimes: pd.DataFrame

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.instruments.to_csv(out / "instruments.csv", index=False)
        self.trades.to_csv(out / "trades.csv", index=False)
        self.curve.to_csv(out / "curve.csv", index=False, float_format="%.8f")
        self.truth_trades.to_csv(out / "truth_trades.csv", index=False, float_format="%.6f")
        self.truth_grid.to_csv(out / "truth_grid.csv", index=False, float_format="%.6f")
        self.regimes.to_csv(out / "regimes.csv", index=False)


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: np.ndarray, x0: float = 0.0) -> np.ndarray:
    x = np.empty(n)
    prev = x0
    eps = rng.normal(size=n)
    for t in range(n):
        prev = phi * prev + sd[t] * eps[t]
        x[t] = prev
    return x


def generate(cfg: Config, seed: int, overrides: dict[str, float] | None = None) -> SyntheticMarket:
    g = dict(cfg.generator)
    g.update(overrides or {})
    rng = np.random.default_rng(seed)
    n_iss, n_b, n_d = int(g["n_issuers"]), int(g["n_bonds"]), int(g["n_days"])
    dates = pd.bdate_range(g["start_date"], periods=n_d)
    day_num = to_days(dates.values)
    end_day = int(day_num[-1])

    # ---------------- regimes ----------------
    shock_d = int(g["shock_day_frac"] * n_d)
    c0, c1 = int(g["crunch_start_frac"] * n_d), int(g["crunch_end_frac"] * n_d)
    regime = np.array(["normal"] * n_d, dtype=object)
    regime[shock_d:] = "post_shock"
    regime[c0:c1] = "crunch"
    vol = np.ones(n_d)
    vol[shock_d : shock_d + int(g["shock_vol_days"])] = g["shock_vol_mult"]
    vol[c0:c1] = np.maximum(vol[c0:c1], 1.5)
    intens_mult = np.where((np.arange(n_d) >= c0) & (np.arange(n_d) < c1), g["crunch_intensity_mult"], 1.0)
    noise_mult = np.where(intens_mult < 1, g["crunch_noise_mult"], 1.0)
    ba_mult = np.where(intens_mult < 1, g["crunch_bidask_mult"], 1.0)

    # ---------------- issuers & bonds ----------------
    r_probs = np.array([0.12, 0.12, 0.14, 0.12, 0.12, 0.10, 0.08, 0.08, 0.06, 0.06])
    iss_rating = rng.choice(len(RATINGS), size=n_iss, p=r_probs)
    iss_sector = rng.integers(0, len(SECTORS), size=n_iss)
    iss_effect = rng.normal(0, 12 + 3 * iss_rating)
    iss_w = 1.0 / np.arange(1, n_iss + 1) ** 0.6
    iss_of_bond = rng.choice(n_iss, size=n_b, p=iss_w / iss_w.sum())
    rating = iss_rating[iss_of_bond]
    sector_idx = iss_sector[iss_of_bond]
    tenor = rng.choice([1, 2, 3, 5, 7, 10, 15], size=n_b, p=[0.08, 0.14, 0.2, 0.24, 0.14, 0.14, 0.06])
    mat_day = end_day + 60 + (rng.uniform(0, 1, n_b) * tenor * 365).astype(np.int64)
    issue_day = mat_day - (tenor * 365.25).astype(np.int64)
    freq = rng.choice([1, 2, 4, 0], size=n_b, p=[0.5, 0.35, 0.1, 0.05])
    seniority = rng.choice(3, size=n_b, p=[0.45, 0.45, 0.10])
    outstanding = np.clip(np.exp(rng.normal(np.log(300), 0.9, n_b)), 10, 10000).round(0)
    callable_ = rng.uniform(size=n_b) < 0.12
    sector_names = np.array(SECTORS)[sector_idx]
    static = (
        12.0 * np.exp(0.33 * rating)
        + np.array([SECTOR_PREM[s] for s in sector_names])
        + np.array([SENIORITY_PREM[SENIORITIES[k]] for k in seniority])
        + 8.0 * (np.log(500.0) - np.log(outstanding))
        + 15.0 * callable_
        + iss_effect[iss_of_bond]
    )
    coupon = np.round(0.07 + (static + 40) / 1e4 + rng.normal(0, 0.0025, n_b), 4)
    coupon = np.where(freq == 0, 0.0, np.clip(coupon, 0.03, 0.18))
    isin = np.array([f"INE{i:05d}S{(i * 7919) % 97:02d}" for i in range(n_b)])

    # ---------------- latent dynamics (n_b x n_d) ----------------
    F = _ar1(rng, n_d, 0.99, 2.0 * vol)
    G = np.stack([_ar1(rng, n_d, 0.985, 1.2 * vol) for _ in SECTORS])
    kappa = 0.03
    phi = np.exp(-kappa)
    idio_sd = 12.0 * (1 + 0.05 * rating)
    e = np.empty((n_b, n_d))
    e[:, 0] = rng.normal(0, idio_sd)
    innov = rng.normal(size=(n_b, n_d)) * (idio_sd * np.sqrt(1 - phi**2))[:, None] * vol[None, :]
    for t in range(1, n_d):
        e[:, t] = phi * e[:, t - 1] + innov[:, t]
    t_rem = (mat_day[:, None] - day_num[None, :]) / 365.0
    term = 14.0 * np.log1p(t_rem) * (1 + 0.12 * rating[:, None])
    beta_r = 0.6 + 0.12 * rating
    shock = np.zeros((n_b, n_d))
    shocked_sector = np.isin(sector_names, list(g["shock_sectors"]))
    shock[:, shock_d:] = g["shock_global_bps"] * beta_r[:, None] / beta_r.mean()
    shock[shocked_sector, shock_d:] += g["shock_sector_bps"]
    fair = static[:, None] + term + beta_r[:, None] * F[None, :] + G[sector_idx] + e + shock

    # ---------------- risk-free curve ----------------
    b0 = 0.068 + np.cumsum(rng.normal(0, 0.0002, n_d))
    betas = np.stack([b0, np.full(n_d, -0.008), np.full(n_d, 0.006), np.full(n_d, -0.004)], 1)
    L = nss_loadings(TENORS_GSEC, 1.6, 8.0)
    gsec = betas @ L.T + rng.normal(0, 0.00005, (n_d, len(TENORS_GSEC)))
    curve = pd.DataFrame(
        {
            "date": np.repeat(dates.strftime("%Y-%m-%d"), len(TENORS_GSEC)),
            "tenor_years": np.tile(TENORS_GSEC, n_d),
            "zero_rate": gsec.ravel(),
        }
    )

    # ---------------- trades ----------------
    age = (day_num[None, :] - issue_day[:, None]) / 365.0
    hetero = rng.gamma(0.6, 1 / 0.6, n_b)
    lam = (
        g["base_trade_intensity"]
        * hetero[:, None]
        * np.exp(0.7 * (np.log(outstanding) - np.log(300))[:, None] - 0.25 * age - 0.08 * rating[:, None])
    )
    p_trade = 1 - np.exp(-np.clip(lam, 0, 3) * intens_mult[None, :])
    traded = rng.uniform(size=(n_b, n_d)) < p_trade
    traded[:, 0] = False
    bi, di = np.nonzero(traded)
    n_tr = len(bi)
    ba_base = 5 + 25 * np.exp(-0.5 * (np.log(outstanding) - np.log(300))) + 2 * rating
    ba = ba_base[bi] * ba_mult[di] * np.exp(rng.normal(0, 0.25, n_tr))
    size_cr = np.round(np.exp(rng.normal(np.log(5), 1.0, n_tr)), 2)
    noise_sd = (0.25 * ba + 4 / np.sqrt(size_cr)) * noise_mult[di]
    noise = noise_sd * rng.standard_t(4, n_tr) / np.sqrt(2.0)
    obs_spread = fair[bi, di] + noise

    val = day_num[di]
    cf = build_cashflows(coupon[bi], freq[bi], mat_day[bi], val)
    zr = (nss_loadings(cf.times, 1.6, 8.0) * betas[di][:, None, :]).sum(-1)
    dirty = dirty_from_curve(cf, zr, obs_spread / 1e4)
    clean = dirty - cf.accrued
    fat = rng.uniform(size=n_tr) < g["outlier_prob"]
    clean = np.where(fat, clean + rng.choice([-1, 1], n_tr) * rng.uniform(3, 8, n_tr), clean)
    order = np.lexsort((bi, di))
    trades = pd.DataFrame(
        {
            "trade_id": np.arange(n_tr),
            "date": dates[di[order]].strftime("%Y-%m-%d"),
            "isin": isin[bi[order]],
            "clean_price": np.round(clean[order], 4),
            "size_cr": size_cr[order],
            "bid_ask_bps": np.round(ba[order], 2),
        }
    )
    truth_trades = pd.DataFrame(
        {
            "trade_id": np.arange(n_tr),
            "fair_spread_bps": fair[bi, di][order],
            "fat_finger": fat[order],
        }
    )

    # ---------------- truth grid (all bonds, every k days) ----------------
    gd = np.arange(int(g["truth_every_days"]), n_d, int(g["truth_every_days"]))
    gb, gdd = np.meshgrid(np.arange(n_b), gd, indexing="ij")
    gb, gdd = gb.ravel(), gdd.ravel()
    truth_grid = pd.DataFrame(
        {
            "date": dates[gdd].strftime("%Y-%m-%d"),
            "isin": isin[gb],
            "fair_spread_bps": fair[gb, gdd],
        }
    )

    instruments = pd.DataFrame(
        {
            "isin": isin,
            "issuer_id": [f"ISS{k:04d}" for k in iss_of_bond],
            "sector": sector_names,
            "rating": np.array(RATINGS)[rating],
            "coupon": coupon,
            "frequency": freq,
            "issue_date": pd.to_datetime(issue_day, unit="D").strftime("%Y-%m-%d"),
            "maturity": pd.to_datetime(mat_day, unit="D").strftime("%Y-%m-%d"),
            "outstanding_cr": outstanding,
            "seniority": np.array(SENIORITIES)[seniority],
            "callable": callable_,
            "currency": "INR",
        }
    )
    regimes = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "regime": regime})
    return SyntheticMarket(instruments, trades, curve, truth_trades, truth_grid, regimes)
