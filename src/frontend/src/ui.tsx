import { ReactNode } from "react";

export const COMP_COLORS: Record<string, string> = {
  aleatoric: "var(--c1)", epistemic: "var(--c2)", staleness: "var(--c3)", liquidity: "var(--c4)",
};
export const BUCKET_COLORS: Record<string, string> = {
  liquid: "var(--c1)", semi_liquid: "var(--c2)", illiquid: "var(--c3)", never_traded: "var(--c4)",
};

export function Card({ title, children, actions }: { title: string; children: ReactNode; actions?: ReactNode }) {
  return (
    <section className="card" aria-label={title}>
      <header><h3>{title}</h3>{actions}</header>
      {children}
    </section>
  );
}
export function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return <div className="kpi"><span>{label}</span><strong>{value}</strong>{sub && <small>{sub}</small>}</div>;
}
export function Loading({ what = "Loading" }: { what?: string }) {
  return <div className="state" role="status"><span className="spinner" aria-hidden />{what}…</div>;
}
export function ErrorBox({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return <div className="state error" role="alert">⚠ {error}{onRetry && <button onClick={onRetry}>Retry</button>}</div>;
}
export function Empty({ text }: { text: string }) {
  return <div className="state empty">{text}</div>;
}
export function Badge({ ok, children }: { ok: boolean | null; children: ReactNode }) {
  return <span className={`badge ${ok === null ? "na" : ok ? "ok" : "bad"}`}>{children}</span>;
}
export const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(d)}%`);
