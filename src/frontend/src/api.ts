export type Interval = { level: number; spread_bps: [number, number]; clean_price: [number, number] };
export type Valuation = {
  isin: string | null;
  valuation_date: string;
  point: { spread_bps: number; clean_price: number; dirty_price: number; accrued: number; ytm: number; modified_duration: number };
  intervals: Interval[];
  confidence_score: number;
  uncertainty: { sigma_bps: number; variance_bps2: Record<string, number>; share: Record<string, number> };
  components: { hbm_bps: number; model_bps: number; matrix_bps: number; matrix_weight: number };
  liquidity: { bucket: string; illiquidity_score: number; trades_in_window: number; staleness_days: number | null; bid_ask_bps: number; n_eff_comparables: number };
  comparables: { isin: string; weight: number; distance: number; rating: number; sector: number }[];
  calibration: { method: string; guarantee: string; drift_inflation: number; ood: null | { ood: boolean; ood_max_abs_z: number } };
  notional_cr?: number | null;
};
export type InstrumentRow = {
  isin: string; issuer_id: string; sector: string; rating: string; coupon: number; frequency: number;
  maturity: string; outstanding_cr: number; seniority: string; bucket: string; spread_bps: number;
  clean_price: number; confidence: number; width90_bps: number;
};
export type Meta = { ratings: string[]; sectors: string[]; seniorities: string[]; buckets: string[]; levels: number[]; as_of: string };

export class ApiError extends Error {}

async function req<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = (data as { detail?: unknown }).detail;
    throw new ApiError(typeof d === "string" ? d : JSON.stringify(d ?? data));
  }
  return data as T;
}

export const api = {
  meta: () => req<Meta>("/api/meta"),
  instruments: (q: string, bucket: string, limit = 200) =>
    req<{ total: number; items: InstrumentRow[] }>(`/api/instruments?q=${encodeURIComponent(q)}&bucket=${bucket}&limit=${limit}`),
  value: (body: unknown) => req<Valuation>("/api/value", body),
  batch: (items: unknown[]) => req<{ items: Valuation[]; portfolio: Record<string, number | string> }>("/api/value/batch", { items }),
  history: (isin: string) => req<{ trades: { date: string; spread_bps: number }[]; band: { date: string; mu: number; lo: number[]; hi: number[] }[] }>(`/api/instruments/${isin}/history`),
  calibration: () => req<Report>("/api/metrics/calibration"),
  runEvaluation: () => req<Report>("/api/evaluation/run", {}),
  stress: (body: unknown) => req<StressResult>("/api/stress", body),
};

export type CovTable = Record<string, { n: number; levels: Record<string, { coverage: number; ok: boolean | null }> }>;
export type EvalResult = {
  dataset: string; n_trades: number; n_test_trades: number;
  coverage: { static: CovTable; online: CovTable };
  reliability: { nominal: number; empirical: number }[];
  scores: { crps_bps: number; winkler90_bps: number; ece_stationary: number; pit_hist: number[]; pit_chi2_p: number };
  width_vs_illiquidity: { L: number; width90: number; bucket: string }[];
  recovery: { shock_step?: number; static_recovery_steps?: number | null; online_recovery_steps?: number | null; rolling_static?: number[]; rolling_online?: number[]; window?: number };
  point: Record<string, Record<string, number>>;
  significance: { baseline: string; dm_stat: number; dm_p: number; rmse_improvement_bps: number; ci95: [number, number] }[];
  gbm_comparison: Record<string, number>;
  median_width_bps: Record<string, Record<string, number | null>>;
  timing_s: Record<string, number>;
};
export type Report = {
  environment: Record<string, string | number>; evaluation_seconds: number;
  sample: EvalResult; holdout: EvalResult;
  invariants: { id: string; name: string; pass: boolean; steps?: number | null }[];
};
export type StressResult = {
  summary: {
    shock_start: string; n_trades_after: number;
    coverage90_after: { static: number | null; online: number | null };
    recovery_steps: { static: number | null; online: number | null };
    rolling: { window: number; shock_index: number; static: number[]; online: number[] };
    online_inflation: number;
  };
  base?: Valuation; shocked?: Valuation;
};
