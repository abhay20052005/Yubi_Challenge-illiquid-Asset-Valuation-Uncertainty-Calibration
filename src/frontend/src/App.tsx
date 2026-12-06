import { useEffect, useState } from "react";
import { api, Meta } from "./api";
import { CalibrationScreen } from "./screens/Calibration";
import { PortfolioScreen } from "./screens/Portfolio";
import { StressScreen } from "./screens/Stress";
import { ValuationScreen } from "./screens/Valuation";
import { ErrorBox, Loading } from "./ui";

const TABS = ["Valuation", "Calibration", "Stress lab", "Portfolio"] as const;
type Tab = (typeof TABS)[number];

export function App() {
  const [tab, setTab] = useState<Tab>("Valuation");
  const [meta, setMeta] = useState<Meta | null>(null), [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.meta().then(setMeta).catch((e) => setErr(e.message)); }, []);
  return (
    <div className="app">
      <header className="top">
        <div><h1>Illiquid Asset Valuation</h1><p>Point estimates with calibrated, decomposed uncertainty{meta && ` · as of ${meta.as_of}`}</p></div>
        <nav role="tablist" aria-label="Screens">
          {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}
        </nav>
      </header>
      <main>
        {err && <ErrorBox error={err} />}
        {!meta && !err && <Loading what="Connecting to engine" />}
        {meta && tab === "Valuation" && <ValuationScreen meta={meta} />}
        {meta && tab === "Calibration" && <CalibrationScreen />}
        {meta && tab === "Stress lab" && <StressScreen meta={meta} />}
        {meta && tab === "Portfolio" && <PortfolioScreen />}
      </main>
    </div>
  );
}
