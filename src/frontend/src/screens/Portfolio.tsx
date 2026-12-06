import { useMemo, useState } from "react";
import { api, Valuation } from "../api";
import { Card, Empty, ErrorBox, Kpi, Loading } from "../ui";

type Row = { isin: string; bucket: string; notional: number; spread: number; price: number; ytm: number; lo90: number; hi90: number; conf: number; sigma: number };
const COLS: { k: keyof Row; label: string }[] = [
  { k: "isin", label: "ISIN" }, { k: "bucket", label: "Bucket" }, { k: "notional", label: "Notional (₹ cr)" },
  { k: "spread", label: "Spread (bps)" }, { k: "price", label: "Clean price" }, { k: "ytm", label: "YTM %" },
  { k: "lo90", label: "90% low" }, { k: "hi90", label: "90% high" }, { k: "sigma", label: "σ (bps)" }, { k: "conf", label: "Confidence" },
];

function parseCsv(text: string): { isin: string; notional_cr: number }[] {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (!lines.length) return [];
  const head = lines[0].toLowerCase().split(",").map((s) => s.trim());
  const iI = head.indexOf("isin"), iN = head.indexOf("notional_cr");
  if (iI < 0) throw new Error("CSV needs an 'isin' column (optional 'notional_cr')");
  return lines.slice(1).map((l) => { const c = l.split(","); return { isin: c[iI].trim(), notional_cr: iN >= 0 ? Number(c[iN]) : 1 }; });
}

export function PortfolioScreen() {
  const [rows, setRows] = useState<Row[] | null>(null), [pf, setPf] = useState<Record<string, number | string> | null>(null);
  const [err, setErr] = useState<string | null>(null), [busy, setBusy] = useState(false);
  const [sort, setSort] = useState<{ k: keyof Row; asc: boolean }>({ k: "conf", asc: true });
  const run = async (items: { isin: string; notional_cr: number }[]) => {
    setBusy(true); setErr(null);
    try {
      const r = await api.batch(items);
      setPf(r.portfolio);
      setRows(r.items.map((v: Valuation) => { const b = v.intervals.find((i) => i.level === 0.9)!; return {
        isin: v.isin ?? "", bucket: v.liquidity.bucket, notional: v.notional_cr ?? 1, spread: v.point.spread_bps,
        price: v.point.clean_price, ytm: v.point.ytm * 100, lo90: b.clean_price[0], hi90: b.clean_price[1],
        conf: v.confidence_score, sigma: v.uncertainty.sigma_bps }; }));
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const sample = async () => {
    const r = await api.instruments("", "", 40);
    await run(r.items.map((i, k) => ({ isin: i.isin, notional_cr: 5 + (k % 5) * 5 })));
  };
  const onFile = async (f: File | undefined) => {
    if (!f) return;
    try { await run(parseCsv(await f.text())); } catch (e) { setErr((e as Error).message); }
  };
  const sorted = useMemo(() => rows && [...rows].sort((a, b) => {
    const x = a[sort.k], y = b[sort.k];
    return (x < y ? -1 : x > y ? 1 : 0) * (sort.asc ? 1 : -1);
  }), [rows, sort]);
  const exportCsv = () => {
    if (!rows) return;
    const csv = [COLS.map((c) => c.k).join(","), ...rows.map((r) => COLS.map((c) => r[c.k]).join(","))].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "valuations.csv"; a.click();
  };
  return (<>
    <div className="toolbar">
      <button className="primary" onClick={sample} disabled={busy}>Use sample portfolio</button>
      <label className="file">Upload CSV (isin, notional_cr)<input type="file" accept=".csv,text/csv" onChange={(e) => onFile(e.target.files?.[0])} /></label>
      <button onClick={exportCsv} disabled={!rows}>Export CSV</button>
    </div>
    {err && <ErrorBox error={err} />}
    {busy && <Loading what="Valuing portfolio" />}
    {!rows && !busy && <Empty text="Load the sample portfolio or upload a CSV of holdings." />}
    {pf && rows && !busy && (<>
      <div className="kpis">
        <Kpi label="Market value (dirty)" value={`₹ ${Number(pf.market_value_cr).toFixed(2)} cr`} sub={`${rows.length} holdings`} />
        <Kpi label="90% half-width (independent)" value={`₹ ${Number(pf.halfwidth90_independent_cr).toFixed(3)} cr`} sub="lower bound" />
        <Kpi label="90% half-width (comonotone)" value={`₹ ${Number(pf.halfwidth90_comonotone_cr).toFixed(3)} cr`} sub="worst-case upper bound" />
      </div>
      <Card title="Holdings">
        <div className="scroll"><table className="tbl"><thead><tr>
          {COLS.map((c) => <th key={c.k} aria-sort={sort.k === c.k ? (sort.asc ? "ascending" : "descending") : "none"}>
            <button className="th" onClick={() => setSort({ k: c.k, asc: sort.k === c.k ? !sort.asc : true })}>{c.label}{sort.k === c.k ? (sort.asc ? " ▲" : " ▼") : ""}</button></th>)}
        </tr></thead><tbody>
          {sorted!.map((r) => <tr key={r.isin}>{COLS.map((c) => <td key={c.k}>{typeof r[c.k] === "number" ? (r[c.k] as number).toFixed(c.k === "notional" ? 0 : 3) : r[c.k]}</td>)}</tr>)}
        </tbody></table></div>
      </Card>
    </>)}
  </>);
}
