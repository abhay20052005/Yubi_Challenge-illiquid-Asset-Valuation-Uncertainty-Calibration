# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Abhay Tripathi
**Institution & Roll Identifier:** VIT Bhopal | 23BAI10766
**GitHub Repository Link:** 
**Target Commit Hash:** <COMMIT_SHA>

## 1. Problem Definition
Most bonds rarely trade. For any instrument and date, estimate fair value from the curve, comparables and sparse, stale own prints. Return intervals whose stated coverage holds, widens as information thins, and survives regime shifts.

## 2. Solution Approach with usecase
A credit desk marks an unquoted NBFC debenture for month-end NAV:
1. Search the ISIN, or enter a new term sheet.
2. Read price, YTM, spread, 50/80/90/95% bands and a confidence score.
3. See why it is uncertain: variance shares, staleness, bid-ask, weighted comparables.
4. Value the book in Portfolio; export CSV with independent and comonotone aggregate bands.
5. Stress spreads or liquidity and watch recalibration.

Trade-offs: model spreads, not prices. Conformal over Bayesian credible intervals: distribution-free, robust to misspecification. The matrix blend weight is chosen on validation data (it chose 0, so matrix pricing stays a baseline and supplies comparables).

## 3. User Interface Design
React + TypeScript on the same port; SVG charts, no CDN.
- **Valuation:** nested bands, decomposition bar, comparables, history band.
- **Calibration:** invariant badges, reliability curve, coverage by bucket/rating/regime, PIT, width vs illiquidity, recovery, Diebold–Mariano tables.
- **Stress lab:** sliders for widening, crunch and staleness.
- **Portfolio:** sortable, upload/export.

All screens have loading, error and empty states.

## 4. System Architecture & Technical Approach
- **Curve:** Nelson–Siegel–Svensson per day; trades become z-spreads.
- **Structure:** y = xᵀβ + a_sector + a_rating + a_issuer + ε. Conjugate Gaussian model, type-II ML for τ, σ; epistemic zᵀA⁻¹z grows for sparse issuers.
- **Dynamics (information before t only):** sector and rating EWMA indices winsorised around yesterday's level; empirical-Bayes issuer drift; own-residual carry ρ(Δ)=a·e^(−κΔ).
- **Scale:** σ² = c₁e^(g₀+g₁logBA) + c₂zᵀA⁻¹z + c₃s²/(1+n_eff) + c₄v(1−ρ²) + c₅s²L, c ≥ 0 by NNLS on its own window. This is the additive decomposition.
- **Calibration:** normalised Mondrian split conformal by liquidity bucket. A running max over buckets makes width monotone; shared scores make levels nested.
- **Shift:** ACI plus a Page–Hinkley detector on log-scores.
- **Price:** exact endpoint mapping (price strictly decreasing in spread).

Vectorised NumPy/SciPy throughout: cash-flow matrices, Newton solvers, searchsorted point-in-time lookups.

## 5. Invariants, Concurrency & Edge Conditions
- **I1:** bit-identical refits; bundled data matches regeneration.
- **I2:** lo ≤ point ≤ hi, nested, finite, prices positive, components sum to σ², typed 422s.
- **I3:** coverage overall, per bucket and on the held-out seed within max(2 pts, 2.58 s.e.).
- **I4:** Hypothesis property tests on staleness, trade count, bid-ask, comparable count.
- **I5:** price↔yield↔spread round-trips; scalar/vectorised parity.
- **I6:** perturbing post-train labels leaves the fit identical; deleting future trades leaves predictions unchanged.
- **I7:** row permutations give identical outputs.
- **I8:** zero/one comparables, never-traded, all-stale, 60 corrupted prints, new issuer and out-of-distribution term sheets give wide, valid, flagged intervals.
- **I9:** online coverage restored in ≤600 steps; alarms only after the shock.
- **I10:** 64 concurrent requests are identical; model arrays read-only.

## 6. Empirical Benchmarks & Performance Metrics
Environment: 2 vCPU x86-64, Python 3.11.9. Synthetic universe with known fair value: 900 bonds, 460 days, ~21k trades. 5-seed bench: 500 bonds, 360 days.

| Metric | Sample | Held-out seed | 5 seeds [95% CI] |
|---|---|---|---|
| 90/95% coverage, stationary | 89.8/94.8 | 90.5/95.3 | 90.6 [89.9, 91.4]/95.6 |
| 90% after shock, static→online | 70.5→89.7 | 72.5→90.1 | 71.8→91.8 |
| ECE | 0.006 | 0.019 | 0.020 |
| RMSE bps: engine/last-trade/matrix/rating-mean | 12.3/30.5/16.8/40.3 | 11.7/17.4/15.3/46.3 | 12.7/27.1/18.2/43.9 |

- Diebold–Mariano p < 1e-7 against every baseline.
- Uncalibrated gradient-boosted quantiles cover 77.9% at nominal 90%.
- Median 90% width by bucket: 43.5, 55.7, 71.0, 73.2 bps.
- Latency p50/p99: 1.11/1.36 ms; throughput 9,820 instruments/s; fit 2.5 s; 362 MB.

## 7. Trade-Off Analysis & Scalability Limits
- **Closed-form hierarchical model vs Gaussian process:** O(p³), p≈250, rather than O(n³).
- **Bucket conformal:** guarantees per bucket, not per bond; the monotone repair costs some sharpness.
- **At 10× scale:** the per-day comparables loop and dense issuer one-hots dominate. Fix: ball-tree/FAISS comparables, sparse Cholesky, issuer-sharded incremental state.

## 8. AI Assistance Audit Log
Claude (Anthropic) was used for generation and review. Real defects caught:
1. ACT/365 yield exponent; fixed with w+k periods.
2. Month-end coupon drift; fixed by stepping from maturity.
3. Winsorising around zero clipped a +160 bp shock (coverage 54%); fixed by centring on the prior index.
4. A bid-ask guess made never-traded bonds look certain; fixed with a fitted model.
5. A coverage test ignored calibration-draw variance.
6. ACI masked misses so the drift detector never fired; moved it to log-scores.
