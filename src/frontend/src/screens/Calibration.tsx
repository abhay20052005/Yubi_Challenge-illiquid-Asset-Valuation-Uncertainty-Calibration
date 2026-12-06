import { useEffect, useState } from "react";
import { api, EvalResult, Report } from "../api";
import { GroupedBars, Histogram, LineChart, Scatter } from "../charts";
import { Badge, BUCKET_COLORS, Card, ErrorBox, Loading, pct } from "../ui";

export function CalibrationScreen() {
  const [rep, setRep] = useState<Report | null>(null);
  const [err, setErr] = useState<string | null>(null), [running, setRunning] = useState(false);
  const [ds, setDs] = useState<"sample" | "holdout">("sample");
  const load = () => { setErr(null); api.calibration().then(setRep).catch((e) => setErr(e.message)); };
  useEffect(load, []);
  const rerun = async () => {
    setRunning(true); setErr(null);
    try { setRep(await api.runEvaluation()); } catch (e) { setErr((e as Error).message); } finally { setRunning(false); }
  };
  if (err) return <ErrorBox error={err} onRetry={load} />;
  if (!rep) return <Loading what="Loading calibration report" />;
  const r: EvalResult = rep[ds];
  return (<>
    <div className="toolbar">
      <div className="seg" role="tablist">
        {(["sample", "holdout"] as const).map((d) => <button key={d} role="tab" aria-selected={ds === d} className={ds === d ? "on" : ""} onClick={() => setDs(d)}>{d === "sample" ? "Sample" : "Held-out seed"}</button>)}
      </div>
      <button className="primary" onClick={rerun} disabled={running}>{running ? "Running…" : "Run sample evaluation"}</button>
    </div>
    <Card title="Invariant thresholds">
      <div className="badges">{rep.invariants.map((i) => <Badge key={i.id} ok={i.pass}>{i.id} · {i.name}{i.steps != null ? ` (${i.steps} steps)` : ""}</Badge>)}</div>
      <p className="muted">{r.dataset}: {r.n_trades.toLocaleString()} trades, {r.n_test_trades.toLocaleString()} held-out test trades. CRPS {r.scores.crps_bps} bps · Winkler(90%) {r.scores.winkler90_bps} bps · ECE {r.scores.ece_stationary}.</p>
    </Card>
    <div className="grid2">
      <Card title="Reliability curve (stationary test window)">
        <LineChart title="reliability" diag xl="nominal coverage" yl="empirical" x0={0} x1={1} y0={0} y1={1}
          series={[{ name: "static conformal", color: "var(--c1)", points: r.reliability.map((p) => [p.nominal, p.empirical]) }]} />
      </Card>
      <Card title="Coverage at 90% by liquidity bucket">
        <CovBars r={r} keys={["bucket:liquid", "bucket:semi_liquid", "bucket:illiquid", "bucket:never_traded"]} />
      </Card>
      <Card title="Coverage at 90% by rating group">
        <CovBars r={r} keys={["rating:AAA..AA-", "rating:A+..A-", "rating:BBB+..BBB-"]} />
      </Card>
      <Card title="Coverage at 90% by regime: static vs online recalibration">
        <CovBars r={r} keys={["regime:normal", "regime:post_shock", "regime:crunch"]} online />
      </Card>
      <Card title={`PIT histogram (χ² p = ${r.scores.pit_chi2_p})`}>
        <Histogram counts={r.scores.pit_hist} title="PIT" />
      </Card>
      <Card title="Interval width vs illiquidity">
        <Scatter title="width vs illiquidity" xl="illiquidity score L" yl="90% width (bps)" colors={BUCKET_COLORS}
          points={r.width_vs_illiquidity.map((p) => ({ x: p.L, y: p.width90, c: p.bucket }))} />
      </Card>
    </div>
    {r.recovery.rolling_static && (
      <Card title={`Coverage recovery after the injected shock (rolling ${r.recovery.window} trades)`}>
        <LineChart title="recovery" xl="trade index (×25)" yl="coverage" x0={0} x1={r.recovery.rolling_static.length} y0={0.3} y1={1}
          markers={[{ x: (r.recovery.shock_step ?? 0) / 25, label: "shock" }]}
          series={[{ name: "static", color: "var(--c3)", points: r.recovery.rolling_static.map((v, i) => [i, v]) },
            { name: "online (ACI + drift)", color: "var(--c1)", points: (r.recovery.rolling_online ?? []).map((v, i) => [i, v]) },
            { name: "nominal 90%", color: "var(--muted)", dashed: true, points: [[0, 0.9], [r.recovery.rolling_static.length, 0.9]] }]} />
        <p className="muted">Steps to restore coverage: static {r.recovery.static_recovery_steps ?? "never"} · online {r.recovery.online_recovery_steps ?? "never"}.</p>
      </Card>)}
    {Object.keys(r.point).length > 0 && (
      <Card title="Point-estimate accuracy vs ground-truth fair value">
        <table className="tbl"><thead><tr><th>Estimator</th><th>RMSE stationary</th><th>RMSE test</th><th>MAE test</th><th>Bias</th></tr></thead><tbody>
          {Object.entries(r.point).filter(([, v]) => typeof v === "object").map(([k, v]) => (
            <tr key={k}><td>{k}</td><td>{v.rmse_bps_stationary}</td><td>{v.rmse_bps_test}</td><td>{v.mae_bps_test}</td><td>{v.bias_bps_test}</td></tr>))}
        </tbody></table>
        <table className="tbl"><thead><tr><th>vs baseline</th><th>DM stat</th><th>p-value</th><th>RMSE gain (bps)</th><th>95% CI</th></tr></thead><tbody>
          {r.significance.map((s) => <tr key={s.baseline}><td>{s.baseline}</td><td>{s.dm_stat}</td><td>{s.dm_p}</td><td>{s.rmse_improvement_bps}</td><td>[{s.ci95[0]}, {s.ci95[1]}]</td></tr>)}
        </tbody></table>
        <p className="muted">Uncalibrated gradient-boosted quantiles reach only {pct(r.gbm_comparison.raw_quantile_coverage90_test_stationary)} at nominal 90%.</p>
      </Card>)}
  </>);
}

function CovBars({ r, keys, online = false }: { r: EvalResult; keys: string[]; online?: boolean }) {
  const lab = (k: string) => k.split(":")[1];
  const series = [{ name: "static", color: "var(--c3)", values: keys.map((k) => r.coverage.static[k]?.n ? r.coverage.static[k].levels["0.9"].coverage : null) }];
  if (online) series.push({ name: "online", color: "var(--c1)", values: keys.map((k) => r.coverage.online[k]?.n ? r.coverage.online[k].levels["0.9"].coverage : null) });
  return <GroupedBars title="coverage" groups={keys.map(lab)} series={series} y0={0} y1={1} refLine={0.9} />;
}
