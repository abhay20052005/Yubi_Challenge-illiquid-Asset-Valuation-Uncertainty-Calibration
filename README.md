# Illiquid Asset Valuation & Uncertainty Calibration — Yubi Problem 2

An inference engine that prices rarely traded fixed-income instruments and returns, for every
instrument and date, a **point estimate** (spread, clean/dirty price, yield) together with **nested,
calibrated prediction intervals** (50/80/90/95%), a **confidence score**, an **additive uncertainty.
decomposition** (aleatoric / epistemic / staleness / liquidity) and the **comparables** it relied on.
Coverage is proven empirically on held-out, time-forward data, on a different-seed universe, and under
injected regime shifts.

## One command

```bash
make run
```

This builds the image (multi-stage: `npm ci` frontend build → slim Python with a hash-verified lockfile),
then inside the container:

1. loads the bundled sample market (`src/data/sample`) and the held-out different-seed market (`src/data/holdout`),
2. fits the engine, runs the headless evaluation, prints a metrics summary and writes `src/results/metrics.json`,
3. serves the React UI and the REST API on **http://localhost:8000** (OpenAPI docs at `/docs`).

Without `make`: `docker build -t yubi-illiquid-valuation:1.0.0 . && docker run --rm --init -p 8000:8000 yubi-illiquid-valuation:1.0.0`

| Other targets | What it does |
|---|---|
| `make test` | 53 tests in Docker: unit, edge, adversarial, property-based (Hypothesis), invariants I1–I10, golden regression |
| `make eval` | headless evaluation only; exit code 1 if any invariant check fails |
| `make bench` | 5-seed benchmark with bootstrap CIs + latency/throughput/memory → `src/results/bench.json` |
| `make lint` | `ruff` + `mypy` |

Measured from a fresh clone, replaying each Dockerfile step with the same pins (2 vCPU x86-64, Python 3.11.9):

| Step | Time |
|---|---|
| `npm ci` + Vite production build (stage 1) | 4.5 s |
| `pip install --require-hashes --no-deps -r requirements.lock`, no cache (stage 2) | 12.1 s |
| entrypoint `run`: evaluation of sample + holdout, then server ready | 22 s |
| `pytest tests` (53 tests) | 36 s |

## Architecture & execution flow

```
CSV (instruments, trades, gov curve) ──► io.loader: pydantic schema, quarantine, canonical sort, z-spread solve
                                                      │
domain.curve: NSS fit per day ◄──────────────────────┘
                                                      ▼
models.hbm  Bayesian hierarchical regression (sector/rating/issuer random effects, empirical-Bayes τ, σ)
service.engine MarketState (point-in-time, information strictly before t):
     robust EWMA market indices (sector + rating group) → dynamic issuer effect → own-trade carry ρ(Δ)
models.matrix  HBM-adjusted comparables (distance on term sheet, liquidity- and age-weighted)
variance terms (aleatoric, epistemic, comparable sparsity, staleness, liquidity) → NNLS weights
calibration.conformal  normalised Mondrian split conformal by liquidity bucket (monotone + nested)
calibration.online     ACI + Page-Hinkley drift detector (rolling recalibration after regime change)
                                                      ▼
service.valuation  spread → price/yield/duration, exact interval mapping, decomposition, comparables
api.app (FastAPI) ──► /api/value, /api/value/batch, /api/instruments, /api/metrics/calibration, /api/stress
src/frontend (React + TS, SVG charts, no CDN) ──► Valuation · Calibration · Stress lab · Portfolio
```

Time-ordered split (config `split`): **train** [0, 50%) → **variance-fit** [50, 60%) → **conformal
calibration** [60, 70%) → **test** [70, 100%]. Every window is disjoint and strictly later than the one before.

## Repository layout

```
├── README.md  SUBMISSION.md  Dockerfile  Makefile  pyproject.toml  requirements.lock (sha256-pinned)
├── src/
│   ├── config/default.yaml        every threshold & hyperparameter (override: --set a.b=value)
│   ├── data/{sample,holdout}/     bundled synthetic markets with ground truth (regenerate: `generate`)
│   ├── illiquid_pricer/           domain/ io/ models/ calibration/ service/ evaluation/ api/
│   ├── frontend/                  React + Vite + TypeScript (package-lock.json, built in Docker)
│   └── results/                   metrics.json, bench.json (written at runtime)
└── tests/                         test_analytics, test_curve_and_conformal, test_ingestion,
                                   test_invariants (I1–I10), test_api, test_golden (+ golden/)
```

## Using your own / out-of-sample data

Provide `instruments.csv`, `trades.csv`, `curve.csv` (columns in `src/illiquid_pricer/io/loader.py`;
`truth_trades.csv`/`regimes.csv` optional) and mount them:

```bash
docker run --rm -v /path/to/data:/data yubi-illiquid-valuation:1.0.0 evaluate --set data.sample_dir=/data
```

Change any constraint live, e.g. `--set calibration.levels=[0.5,0.9,0.99]` or
`--set model.liquidity.bucket_edges=[0.3,0.6]`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/meta` | status, as-of date, enums |
| GET | `/api/instruments?q=&bucket=` | universe with current estimate, width, confidence |
| GET | `/api/instruments/{isin}/history` | trades + point-in-time estimate band |
| POST | `/api/value` | `{isin}` or `{instrument: term sheet}`, optional `valuation_date` |
| POST | `/api/value/batch` | up to 5,000 items + portfolio value and aggregated uncertainty |
| GET | `/api/metrics/calibration` | full evaluation report (sample + holdout + invariants) |
| POST | `/api/evaluation/run` | re-run the sample evaluation |
| POST | `/api/stress` | replay test window with spread widening / liquidity crunch / stale data |
