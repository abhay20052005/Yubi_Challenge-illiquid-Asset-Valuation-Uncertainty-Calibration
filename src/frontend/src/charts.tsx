import { ReactNode } from "react";

// Lightweight SVG charts: no runtime dependency, fully typed, theme via CSS variables.
type Series = { name: string; points: [number, number][]; color: string; dashed?: boolean };
const W = 520, H = 250, M = { l: 44, r: 12, t: 22, b: 30 };

function scale(d0: number, d1: number, r0: number, r1: number) {
  const span = d1 - d0 || 1;
  return (v: number) => r0 + ((v - d0) / span) * (r1 - r0);
}
function ticks(a: number, b: number, n = 5) {
  const step = (b - a) / n;
  return Array.from({ length: n + 1 }, (_, i) => a + i * step);
}
const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

function Frame({ x0, x1, y0, y1, xl, yl, children, title }: {
  x0: number; x1: number; y0: number; y1: number; xl?: string; yl?: string; children: ReactNode; title: string;
}) {
  const sx = scale(x0, x1, M.l, W - M.r), sy = scale(y0, y1, H - M.b, M.t);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title} className="chart">
      {ticks(y0, y1).map((t) => (
        <g key={`y${t}`}>
          <line x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} className="grid" />
          <text x={M.l - 6} y={sy(t) + 4} textAnchor="end" className="tick">{fmt(t)}</text>
        </g>
      ))}
      {ticks(x0, x1).map((t) => (
        <text key={`x${t}`} x={sx(t)} y={H - M.b + 16} textAnchor="middle" className="tick">{fmt(t)}</text>
      ))}
      {xl && <text x={(M.l + W - M.r) / 2} y={H - 2} textAnchor="middle" className="axis">{xl}</text>}
      {yl && <text x={4} y={10} className="axis">{yl}</text>}
      {children}
    </svg>
  );
}

export function LineChart({ series, x0, x1, y0, y1, xl, yl, title, markers = [], diag = false }: {
  series: Series[]; x0: number; x1: number; y0: number; y1: number; xl?: string; yl?: string; title: string;
  markers?: { x: number; label: string }[]; diag?: boolean;
}) {
  const sx = scale(x0, x1, M.l, W - M.r), sy = scale(y0, y1, H - M.b, M.t);
  return (
    <figure>
      <Frame {...{ x0, x1, y0, y1, xl, yl, title }}>
        {diag && <line x1={sx(x0)} y1={sy(x0)} x2={sx(x1)} y2={sy(x1)} className="ref" />}
        {markers.map((m) => (
          <g key={m.label}>
            <line x1={sx(m.x)} x2={sx(m.x)} y1={M.t} y2={H - M.b} className="marker" />
            <text x={sx(m.x) + 4} y={M.t + 10} className="tick">{m.label}</text>
          </g>
        ))}
        {series.map((s) => (
          <g key={s.name}>
            <polyline fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? "5 4" : undefined}
              points={s.points.map(([x, y]) => `${sx(x)},${sy(Math.max(y0, Math.min(y1, y)))}`).join(" ")} />
            {s.points.length < 30 && s.points.map(([x, y], i) => <circle key={i} cx={sx(x)} cy={sy(y)} r={2.5} fill={s.color} />)}
          </g>
        ))}
      </Frame>
      <Legend items={series.map((s) => ({ name: s.name, color: s.color }))} />
    </figure>
  );
}

export function Legend({ items }: { items: { name: string; color: string }[] }) {
  return (
    <figcaption className="legend">
      {items.map((i) => (<span key={i.name}><i style={{ background: i.color }} />{i.name}</span>))}
    </figcaption>
  );
}

export function GroupedBars({ groups, series, y0 = 0, y1 = 1, refLine, title }: {
  groups: string[]; series: { name: string; values: (number | null)[]; color: string }[]; y0?: number; y1?: number;
  refLine?: number; title: string;
}) {
  const sy = scale(y0, y1, H - M.b, M.t);
  const gw = (W - M.l - M.r) / Math.max(groups.length, 1);
  const bw = (gw * 0.75) / series.length;
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title} className="chart">
        {ticks(y0, y1).map((t) => (
          <g key={t}>
            <line x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={M.l - 6} y={sy(t) + 4} textAnchor="end" className="tick">{fmt(t)}</text>
          </g>
        ))}
        {groups.map((g, gi) => (
          <g key={g}>
            {series.map((s, si) => {
              const v = s.values[gi];
              if (v === null || v === undefined) return null;
              const x = M.l + gi * gw + gw * 0.125 + si * bw;
              return (
                <rect key={s.name} x={x} width={bw - 2} y={sy(Math.min(v, y1))} height={sy(y0) - sy(Math.min(v, y1))} fill={s.color} rx={2}>
                  <title>{`${g} · ${s.name}: ${v.toFixed(3)}`}</title>
                </rect>
              );
            })}
            <text x={M.l + gi * gw + gw / 2} y={H - M.b + 16} textAnchor="middle" className="tick">{g}</text>
          </g>
        ))}
        {refLine !== undefined && <line x1={M.l} x2={W - M.r} y1={sy(refLine)} y2={sy(refLine)} className="ref" />}
      </svg>
      <Legend items={series} />
    </figure>
  );
}

export function Scatter({ points, colors, xl, yl, title }: {
  points: { x: number; y: number; c: string }[]; colors: Record<string, string>; xl: string; yl: string; title: string;
}) {
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const x0 = Math.min(...xs, 0), x1 = Math.max(...xs, 1), y0 = 0, y1 = Math.max(...ys, 1) * 1.05;
  const sx = scale(x0, x1, M.l, W - M.r), sy = scale(y0, y1, H - M.b, M.t);
  return (
    <figure>
      <Frame {...{ x0, x1, y0, y1, xl, yl, title }}>
        {points.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={2.6} fill={colors[p.c]} opacity={0.7} />)}
      </Frame>
      <Legend items={Object.entries(colors).map(([name, color]) => ({ name, color }))} />
    </figure>
  );
}

export function Histogram({ counts, title }: { counts: number[]; title: string }) {
  const max = Math.max(...counts, 1);
  const total = counts.reduce((a, b) => a + b, 0);
  return (
    <GroupedBars groups={counts.map((_, i) => (i / counts.length).toFixed(1))} title={title}
      series={[{ name: "PIT frequency", values: counts.map((c) => c / total), color: "var(--c1)" }]}
      y0={0} y1={(max / total) * 1.2} refLine={1 / counts.length} />
  );
}

export function NestedBands({ intervals, point, unit, field }: {
  intervals: { level: number; lo: number; hi: number }[]; point: number; unit: string; field: string;
}) {
  const lo = Math.min(...intervals.map((i) => i.lo)), hi = Math.max(...intervals.map((i) => i.hi));
  const pad = (hi - lo) * 0.08 || 1;
  const sx = scale(lo - pad, hi + pad, 16, W - 16);
  const sorted = [...intervals].sort((a, b) => b.level - a.level);
  const h = 74;
  return (
    <svg viewBox={`0 0 ${W} ${h}`} className="chart" role="img" aria-label={`Nested prediction intervals for ${field}`}>
      {sorted.map((iv, k) => {
        const th = 30 - k * 6;
        return (
          <g key={iv.level}>
            <rect x={sx(iv.lo)} width={Math.max(1, sx(iv.hi) - sx(iv.lo))} y={22 - th / 2 + 8} height={th}
              className={`band b${k}`} rx={3}><title>{`${(iv.level * 100).toFixed(0)}%: ${iv.lo.toFixed(3)} – ${iv.hi.toFixed(3)} ${unit}`}</title></rect>
          </g>
        );
      })}
      <line x1={sx(point)} x2={sx(point)} y1={6} y2={54} className="pointline" />
      <text x={sx(lo)} y={h - 4} className="tick" textAnchor="start">{lo.toFixed(2)}</text>
      <text x={sx(point)} y={h - 4} className="tick strong" textAnchor="middle">{point.toFixed(3)} {unit}</text>
      <text x={sx(hi)} y={h - 4} className="tick" textAnchor="end">{hi.toFixed(2)}</text>
    </svg>
  );
}

export function StackedBar({ parts }: { parts: { name: string; value: number; color: string }[] }) {
  const tot = parts.reduce((a, p) => a + p.value, 0) || 1;
  let acc = 0;
  return (
    <figure>
      <svg viewBox={`0 0 ${W} 34`} className="chart" role="img" aria-label="Uncertainty decomposition">
        {parts.map((p) => {
          const x = 4 + (acc / tot) * (W - 8);
          const w = (p.value / tot) * (W - 8);
          acc += p.value;
          return <rect key={p.name} x={x} y={4} width={Math.max(0, w)} height={26} fill={p.color}><title>{`${p.name}: ${(100 * p.value / tot).toFixed(1)}%`}</title></rect>;
        })}
      </svg>
      <Legend items={parts.map((p) => ({ name: `${p.name} ${(100 * p.value / tot).toFixed(0)}%`, color: p.color }))} />
    </figure>
  );
}
