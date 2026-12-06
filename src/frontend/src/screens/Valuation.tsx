import { useEffect, useState } from "react";
import { api, InstrumentRow, Meta, Valuation } from "../api";
import { LineChart, NestedBands, StackedBar } from "../charts";
import { Badge, BUCKET_COLORS, Card, COMP_COLORS, Empty, ErrorBox, Kpi, Loading, pct } from "../ui";

const blankTerms = { isin: "CUSTOM-001", issuer_id: "ISS9999", sector: "NBFC", rating: "A", coupon: 0.09, frequency: 2,
  issue_date: "2024-06-01", maturity: "2030-06-01", outstanding_cr: 250, seniority: "secured", callable: false };

export function ValuationScreen({ meta }: { meta: Meta }) {
  const [q, setQ] = useState(""), [bucket, setBucket] = useState("");
  const [rows, setRows] = useState<InstrumentRow[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [val, setVal] = useState<Valuation | null>(null);
  const [hist, setHist] = useState<Awaited<ReturnType<typeof api.history>> | null>(null);
  const [err, setErr] = useState<string | null>(null), [busy, setBusy] = useState(false);
  const [mode, setMode] = useState<"universe" | "custom">("universe");
  const [terms, setTerms] = useState(blankTerms);

  useEffect(() => {
    const t = setTimeout(() => api.instruments(q, bucket).then((r) => setRows(r.items)).catch((e) => setErr(String(e.message))), 200);
    return () => clearTimeout(t);
  }, [q, bucket]);

  const pick = async (isin: string) => {
    setSel(isin); setBusy(true); setErr(null);
    try {
      const [v, h] = await Promise.all([api.value({ isin }), api.history(isin)]);
      setVal(v); setHist(h);
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const priceCustom = async () => {
    setBusy(true); setErr(null); setHist(null); setSel(null);
    try { setVal(await api.value({ instrument: terms })); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };

  return (
    <div className="split">
      <aside className="card list" aria-label="Instrument picker">
        <div className="seg" role="tablist">
          <button role="tab" aria-selected={mode === "universe"} className={mode === "universe" ? "on" : ""} onClick={() => setMode("universe")}>Universe</button>
          <button role="tab" aria-selected={mode === "custom"} className={mode === "custom" ? "on" : ""} onClick={() => setMode("custom")}>Custom term sheet</button>
        </div>
        {mode === "universe" ? (<>
          <div className="row">
            <input aria-label="Search instruments" placeholder="Search ISIN / issuer / sector" value={q} onChange={(e) => setQ(e.target.value)} />
            <select aria-label="Liquidity bucket" value={bucket} onChange={(e) => setBucket(e.target.value)}>
              <option value="">All buckets</option>{meta.buckets.map((b) => <option key={b}>{b}</option>)}
            </select>
          </div>
          {!rows ? <Loading /> : rows.length === 0 ? <Empty text="No instruments match." /> : (
            <ul className="picker">
              {rows.map((r) => (
                <li key={r.isin}><button className={sel === r.isin ? "on" : ""} onClick={() => pick(r.isin)}>
                  <b>{r.isin}</b><span>{r.rating} · {r.sector} · {r.maturity}</span>
                  <i className="dot" style={{ background: BUCKET_COLORS[r.bucket] }} title={r.bucket} />
                </button></li>
              ))}
            </ul>
          )}
        </>) : (
          <form className="terms" onSubmit={(e) => { e.preventDefault(); void priceCustom(); }}>
            {(["isin", "issuer_id", "issue_date", "maturity"] as const).map((k) => (
              <label key={k}>{k}<input value={terms[k]} onChange={(e) => setTerms({ ...terms, [k]: e.target.value })} /></label>))}
            <label>sector<select value={terms.sector} onChange={(e) => setTerms({ ...terms, sector: e.target.value })}>{meta.sectors.map((s) => <option key={s}>{s}</option>)}</select></label>
            <label>rating<select value={terms.rating} onChange={(e) => setTerms({ ...terms, rating: e.target.value })}>{meta.ratings.map((s) => <option key={s}>{s}</option>)}</select></label>
            <label>seniority<select value={terms.seniority} onChange={(e) => setTerms({ ...terms, seniority: e.target.value })}>{meta.seniorities.map((s) => <option key={s}>{s}</option>)}</select></label>
            <label>coupon (decimal)<input type="number" step="0.0005" value={terms.coupon} onChange={(e) => setTerms({ ...terms, coupon: Number(e.target.value) })} /></label>
            <label>frequency<select value={terms.frequency} onChange={(e) => setTerms({ ...terms, frequency: Number(e.target.value) })}>{[0, 1, 2, 4, 12].map((f) => <option key={f} value={f}>{f}</option>)}</select></label>
            <label>outstanding (₹ cr)<input type="number" value={terms.outstanding_cr} onChange={(e) => setTerms({ ...terms, outstanding_cr: Number(e.target.value) })} /></label>
            <button type="submit" className="primary">Value instrument</button>
          </form>
        )}
      </aside>
      <div className="main">
        {err && <ErrorBox error={err} />}
        {busy && <Loading what="Valuing" />}
        {!val && !busy && !err && <Empty text="Pick an instrument or enter a term sheet to see its valuation and calibrated uncertainty." />}
        {val && !busy && <ValuationView v={val} hist={hist} />}
      </div>
    </div>
  );
}

function ValuationView({ v, hist }: { v: Valuation; hist: Awaited<ReturnType<typeof api.history>> | null }) {
  const iv90 = v.intervals.find((i) => i.level === 0.9) ?? v.intervals[v.intervals.length - 1];
  const dates = hist?.band.map((b) => b.date) ?? [];
  const xi = (d: string) => (dates.length ? (new Date(d).getTime() - new Date(dates[0]).getTime()) / 864e5 : 0);
  return (<>
    <div className="kpis">
      <Kpi label="Clean price" value={v.point.clean_price.toFixed(3)} sub={`90%: ${iv90.clean_price[0].toFixed(3)} – ${iv90.clean_price[1].toFixed(3)}`} />
      <Kpi label="Yield (YTM)" value={pct(v.point.ytm, 3)} sub={`Mod. duration ${v.point.modified_duration.toFixed(2)}`} />
      <Kpi label="Z-spread" value={`${v.point.spread_bps.toFixed(1)} bps`} sub={`σ ${v.uncertainty.sigma_bps.toFixed(1)} bps`} />
      <Kpi label="Confidence score" value={v.confidence_score.toFixed(0)} sub="50 = typical width; higher = tighter" />
    </div>
    <Card title={`${v.isin ?? "Custom instrument"} · as of ${v.valuation_date}`}
      actions={<span className="badge" style={{ background: BUCKET_COLORS[v.liquidity.bucket] }}>{v.liquidity.bucket}</span>}>
      <h4>Nested prediction intervals — clean price</h4>
      <NestedBands field="price" unit="" point={v.point.clean_price}
        intervals={v.intervals.map((i) => ({ level: i.level, lo: i.clean_price[0], hi: i.clean_price[1] }))} />
      <h4>Nested prediction intervals — spread (bps)</h4>
      <NestedBands field="spread" unit="bps" point={v.point.spread_bps}
        intervals={v.intervals.map((i) => ({ level: i.level, lo: i.spread_bps[0], hi: i.spread_bps[1] }))} />
      <table className="tbl compact"><thead><tr><th>Level</th><th>Spread (bps)</th><th>Clean price</th></tr></thead><tbody>
        {v.intervals.map((i) => <tr key={i.level}><td>{pct(i.level, 0)}</td><td>{i.spread_bps[0].toFixed(1)} – {i.spread_bps[1].toFixed(1)}</td><td>{i.clean_price[0].toFixed(3)} – {i.clean_price[1].toFixed(3)}</td></tr>)}
      </tbody></table>
      <p className="muted">{v.calibration.method}. Guarantee: {v.calibration.guarantee}.{v.calibration.drift_inflation > 1 && ` Drift inflation ×${v.calibration.drift_inflation}.`}
        {v.calibration.ood?.ood && <Badge ok={false}>out-of-distribution term sheet: widened</Badge>}</p>
    </Card>
    <div className="grid2">
      <Card title="Where the uncertainty comes from (variance share)">
        <StackedBar parts={Object.entries(v.uncertainty.variance_bps2).map(([k, val]) => ({ name: k, value: val, color: COMP_COLORS[k] }))} />
        <dl className="facts">
          <dt>Illiquidity score</dt><dd>{v.liquidity.illiquidity_score.toFixed(3)}</dd>
          <dt>Own trades (60d)</dt><dd>{v.liquidity.trades_in_window}</dd>
          <dt>Staleness</dt><dd>{v.liquidity.staleness_days === null ? "never traded" : `${v.liquidity.staleness_days} days`}</dd>
          <dt>Bid-ask (est.)</dt><dd>{v.liquidity.bid_ask_bps.toFixed(1)} bps</dd>
          <dt>HBM / model / matrix</dt><dd>{v.components.hbm_bps.toFixed(1)} / {v.components.model_bps.toFixed(1)} / {v.components.matrix_bps.toFixed(1)}</dd>
        </dl>
      </Card>
      <Card title={`Top comparables (n_eff ${v.liquidity.n_eff_comparables.toFixed(1)})`}>
        {v.comparables.length === 0 ? <Empty text="No recently traded comparables — epistemic term widens the interval." /> : (
          <table className="tbl compact"><thead><tr><th>ISIN</th><th>Weight</th><th>Distance</th></tr></thead><tbody>
            {v.comparables.map((c) => <tr key={c.isin}><td>{c.isin}</td><td><span className="wbar" style={{ width: `${c.weight * 100}%` }} />{pct(c.weight)}</td><td>{c.distance.toFixed(3)}</td></tr>)}
          </tbody></table>)}
      </Card>
    </div>
    {hist && hist.band.length > 0 && (
      <Card title="Point-in-time estimate vs observed trades (spread, bps)">
        <LineChart title="history" xl="days" yl="bps" x0={0} x1={xi(dates[dates.length - 1])}
          y0={Math.min(...hist.band.map((b) => b.lo[2]), ...hist.trades.filter((t) => xi(t.date) >= 0).map((t) => t.spread_bps)) - 5}
          y1={Math.max(...hist.band.map((b) => b.hi[2]), ...hist.trades.filter((t) => xi(t.date) >= 0).map((t) => t.spread_bps)) + 5}
          series={[
            { name: "estimate", color: "var(--c1)", points: hist.band.map((b) => [xi(b.date), b.mu]) },
            { name: "90% lower", color: "var(--c2)", dashed: true, points: hist.band.map((b) => [xi(b.date), b.lo[2]]) },
            { name: "90% upper", color: "var(--c2)", dashed: true, points: hist.band.map((b) => [xi(b.date), b.hi[2]]) },
            { name: "trades", color: "var(--c4)", points: hist.trades.filter((t) => xi(t.date) >= 0).map((t) => [xi(t.date), t.spread_bps]) },
          ]} />
      </Card>)}
  </>);
}
