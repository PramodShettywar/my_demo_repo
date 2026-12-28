// Shared building blocks.
import { AlertTriangle, Circle, Info, Octagon, Triangle } from "lucide-react";
import type { ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { inr, num, PATTERNS, prob, Risk, STATUS, Txn, when } from "./api";

export const RISK_COLOR: Record<Risk, string> = {
  LOW: "var(--good)", MEDIUM: "var(--warning)", HIGH: "var(--serious)", CRITICAL: "var(--critical)",
};
const RISK_ICON = { LOW: Circle, MEDIUM: Triangle, HIGH: AlertTriangle, CRITICAL: Octagon };

/** Risk band: shape, colour and text, so meaning never depends on colour alone. */
export function RiskTag({ risk }: { risk: Risk | null }) {
  if (!risk) return <span className="muted">Not scored</span>;
  const Icon = RISK_ICON[risk];
  return <span className="risk"><Icon size={13} fill={RISK_COLOR[risk]} color={risk === "HIGH" ? "var(--ink)" : RISK_COLOR[risk]} strokeWidth={risk === "HIGH" ? 1.6 : 2} aria-hidden />{risk[0] + risk.slice(1).toLowerCase()}</span>;
}

export function Panel({ title, sub, action, children }: { title: string; sub?: string; action?: ReactNode; children: ReactNode }) {
  return <section className="panel"><header><div><h2>{title}</h2>{sub && <p>{sub}</p>}</div>{action}</header>{children}</section>;
}

export function Page({ title, sub, action, children }: { title: string; sub?: ReactNode; action?: ReactNode; children: ReactNode }) {
  return <><div className="head"><div><h1>{title}</h1>{sub && <p>{sub}</p>}</div>{action}</div>{children}</>;
}

export const Notice = ({ children }: { children: ReactNode }) =>
  <div className="notice"><Info size={15} aria-hidden /><div>{children}</div></div>;

/** Loading and error states for one resource. */
export function Pending({ error, retry }: { error?: string; retry?: () => void }) {
  return error
    ? <div className="notice" role="alert"><span className="error">Could not load this: {error}</span>{retry && <button className="btn" onClick={retry}>Try again</button>}</div>
    : <p className="muted" role="status">Loading…</p>;
}

/** Labelled horizontal bars with the value at the tip. */
export function Bars({ rows, color }: { rows: { label: ReactNode; value: number; text: string; color?: string; title?: string }[]; color?: string }) {
  const max = Math.max(...rows.map((r) => r.value), 1e-9);
  return <div className="bars">{rows.map((r, i) => [
    <div key={`l${i}`}>{r.label}</div>,
    <div key={`b${i}`} className="track" title={r.title}><i style={{ width: `calc((100% - 78px) * ${r.value / max})`, background: r.color ?? color }} /><span>{r.text}</span></div>,
  ])}</div>;
}

/** Transactions table; rows open the investigation page. */
export function TxnTable({ rows, links, compact }: { rows: Txn[]; links?: boolean; compact?: boolean }) {
  const go = useNavigate();
  if (!rows.length) return <p className="muted">No transactions match.</p>;
  return <div className="scroll"><table>
    <thead><tr>
      <th>Transaction</th><th>Time</th>{!compact && <th>Type</th>}<th>Payer</th><th>Payee</th><th className="r">Amount</th>
      <th className="r">Fraud probability</th><th>Risk</th>{links ? <th>Link</th> : <th>Closest pattern</th>}{!compact && <th>Review</th>}
    </tr></thead>
    <tbody>{rows.map((t) => <tr key={t.txn_id} className="link" style={{ cursor: "pointer" }} onClick={() => go(`/transactions/${t.txn_id}`)}>
      <td><Link to={`/transactions/${t.txn_id}`} onClick={(e) => e.stopPropagation()}>{t.txn_id}</Link></td>
      <td className="num">{when(t.timestamp)}</td>{!compact && <td>{t.channel} {t.txn_type}</td>}
      <td>{t.customer_id}</td><td>{t.beneficiary_id}</td><td className="r">{inr(t.amount)}</td>
      <td className="r">{t.probability === null ? "–" : prob(t.probability)}</td><td><RiskTag risk={t.risk} /></td>
      <td>{links ? t.links?.join(", ").replaceAll("same ", "") : t.pattern ? PATTERNS[t.pattern] : "–"}</td>
      {!compact && <td>{t.risk === "LOW" && t.review_status === "UNREVIEWED" ? <span className="muted">Not needed</span> : STATUS[t.review_status]}</td>}
    </tr>)}</tbody>
  </table></div>;
}

/** Tooltip shared by all charts. */
export function Tip({ active, payload, label, title, fmt = num }: any) {
  if (!active || !payload?.length) return null;
  return <div className="tip"><strong>{title ? title(label, payload) : label}</strong>
    {[...payload].reverse().map((p: any) => <div key={p.dataKey ?? p.name}><i className="dot" style={{ background: p.color ?? p.fill }} />{p.name}<b>{fmt(p.value)}</b></div>)}
  </div>;
}

export const Legend = ({ items }: { items: [string, string][] }) =>
  <div className="legend">{items.map(([name, color]) => <span key={name}><i className="dot" style={{ background: color }} />{name}</span>)}</div>;

export const axis = { tick: { fill: "var(--ink-2)", fontSize: 12 }, tickLine: false, axisLine: { stroke: "var(--line)" } } as const;
