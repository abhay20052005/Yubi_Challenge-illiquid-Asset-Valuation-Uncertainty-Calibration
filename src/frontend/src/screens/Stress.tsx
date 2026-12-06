import { useEffect, useState } from "react";
import { api, InstrumentRow, Meta, StressResult } from "../api";
import { LineChart } from "../charts";
import { Card, ErrorBox, Kpi, Loading, pct } from "../ui";

export function StressScreen({ meta }: { meta: Meta }) {
  const [widen, setWiden] = useState(150), [crunch, setCrunch] = useState(0.5), [stale, setStale] = useState(0);
  const [sectors, setSectors] = useState<string[]>(["NBFC"]);
  const [isin, setIsin] = useState(""), [opts, setOpts] = useState<InstrumentRow[]>([]);
  const [res, setRes] = useState<StressResult | null>(null), [err, setErr] = useState<string | null>(null), [busy, setBusy] = useState(false);
  useEffect(() => { api.instruments("NBFC", "", 100).then((r) => { setOpts(r.items); if (r.items[0]) setIsin(r.items[0].isin); }).catch((e) => setErr(e.message)); }, []);
  const run = async () => {
    setBusy(true); setErr(null);
    try { setRes(await api.stress({ widen_bps: widen, sectors, crunch, stale_days: stale, isin: isin || null })); }
    catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const s = res?.summary;
  const iv = (v: StressResult["base"]) => v?.intervals.find((i) => i.level === 0.9);
  return (<div className="split">
    <aside className="card controls" aria-label="Shock controls">
      <label>Spread widening: <b>{widen} bps</b><input type="range" min={-100} max={400} step={10} value={widen} onChange={(e) => setWiden(Number(e.target.value))} /></label>
      <label>Liquidity crunch (share of trades removed): <b>{pct(crunch, 0)}</b><input type="range" min={0} max={0.9} step={0.05} value={crunch} onChange={(e) => setCrunch(Number(e.target.value))} /></label>
      <label>Stale data (drop last N days): <b>{stale}</b><input type="range" min={0} max={60} step={5} value={stale} onChange={(e) => setStale(Number(e.target.value))} /></label>
      <fieldset><legend>Shocked sectors (none = all)</legend>
        <div className="chips">{meta.sectors.map((x) => (
          <button key={x} type="button" aria-pressed={sectors.includes(x)} className={sectors.includes(x) ? "on" : ""}
            onClick={() => setSectors(sectors.includes(x) ? sectors.filter((y) => y !== x) : [...sectors, x])}>{x}</button>))}</div>
      </fieldset>
      <label>Instrument to watch<select value={isin} onChange={(e) => setIsin(e.target.value)}>{opts.map((o) => <option key={o.isin} value={o.isin}>{o.isin} · {o.rating} · {o.bucket}</option>)}</select></label>
      <button className="primary" onClick={run} disabled={busy}>{busy ? "Replaying…" : "Apply shock & replay"}</button>
      <p className="muted">Parameters stay frozen; the test window is replayed with the shocked tape, so you see how the point-in-time engine and the online calibrator react.</p>
    </aside>
    <div className="main">
      {err && <ErrorBox error={err} />}
      {busy && <Loading what="Replaying test window" />}
      {!res && !busy && <div className="state empty">Set a shock and replay to see the response.</div>}
      {s && !busy && (<>
        <div className="kpis">
          <Kpi label="90% coverage after shock — static" value={pct(s.coverage90_after.static)} sub={`recovery: ${s.recovery_steps.static ?? "not within window"}`} />
          <Kpi label="90% coverage after shock — online" value={pct(s.coverage90_after.online)} sub={`recovery: ${s.recovery_steps.online ?? "not within window"} steps`} />
          <Kpi label="Trades after shock" value={String(s.n_trades_after)} sub={`shock starts ${s.shock_start}`} />
          <Kpi label="Online inflation" value={`×${s.online_inflation.toFixed(2)}`} />
        </div>
        {res.base && res.shocked && (
          <Card title={`${res.base.isin}: base vs shocked`}>
            <table className="tbl"><thead><tr><th></th><th>Spread</th><th>Clean price</th><th>90% price band</th><th>Bucket</th><th>Confidence</th></tr></thead><tbody>
              {(["base", "shocked"] as const).map((k) => { const v = res[k]!; const b = iv(v)!; return (
                <tr key={k}><td>{k}</td><td>{v.point.spread_bps.toFixed(1)} bps</td><td>{v.point.clean_price.toFixed(3)}</td><td>{b.clean_price[0].toFixed(3)} – {b.clean_price[1].toFixed(3)}</td><td>{v.liquidity.bucket}</td><td>{v.confidence_score.toFixed(0)}</td></tr>); })}
            </tbody></table>
          </Card>)}
        <Card title={`Rolling 90% coverage (window ${s.rolling.window} trades)`}>
          <LineChart title="rolling coverage" xl="trade index (×10)" yl="coverage" x0={0} x1={s.rolling.static.length} y0={0.2} y1={1}
            markers={[{ x: s.rolling.shock_index, label: "shock" }]}
            series={[{ name: "static", color: "var(--c3)", points: s.rolling.static.map((v, i) => [i, v]) },
              { name: "online", color: "var(--c1)", points: s.rolling.online.map((v, i) => [i, v]) },
              { name: "nominal", color: "var(--muted)", dashed: true, points: [[0, 0.9], [s.rolling.static.length, 0.9]] }]} />
        </Card>
      </>)}
    </div>
  </div>);
}
