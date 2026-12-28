// Overview and Trends pages.
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { dayLabel, inr, inrShort, num, Overview, pct, PATTERNS, Risk, Trends, Txn, useApi } from "./api";
import { axis, Bars, Legend, Page, Panel, Pending, RISK_COLOR, RiskTag, Tip, TxnTable } from "./ui";

const BANDS: [string, string, string][] = [["critical", "Critical", RISK_COLOR.CRITICAL], ["high", "High", RISK_COLOR.HIGH], ["medium", "Medium", RISK_COLOR.MEDIUM]];

function DailyAlerts({ rows }: { rows: Trends["daily"] }) {
  return <><Legend items={BANDS.map(([, n, c]) => [n, c])} />
    <ResponsiveContainer width="100%" height={285}>
      <BarChart data={rows} margin={{ left: -18, right: 4, top: 4 }} barCategoryGap="28%">
        <CartesianGrid vertical={false} stroke="var(--grid)" />
        <XAxis dataKey="day" tickFormatter={dayLabel} minTickGap={24} {...axis} /><YAxis allowDecimals={false} {...axis} axisLine={false} />
        <Tooltip cursor={{ fill: "var(--raised)" }} content={<Tip title={(d: string) => dayLabel(d)} />} />
        {BANDS.map(([k, n, c], i) => <Bar key={k} dataKey={k} name={n} stackId="a" fill={c} stroke="var(--surface)" strokeWidth={1} maxBarSize={24} radius={i === 2 ? [4, 4, 0, 0] : 0} isAnimationActive={false} />)}
      </BarChart>
    </ResponsiveContainer></>;
}

export function OverviewPage() {
  const o = useApi<Overview>("/overview"), t = useApi<Trends>("/trends");
  const top = useApi<{ items: Txn[] }>("/transactions?alerts_only=true&status=UNREVIEWED&sort=probability&limit=8");
  const mules = useApi<{ account_id: string; alerts: number; alert_value: number; counterparties: number }[]>("/accounts/top?role=payee&limit=7");
  if (!o.data || !t.data) return <Page title="Overview"><Pending error={o.error ?? t.error} retry={() => { o.reload(); t.reload(); }} /></Page>;
  const d = o.data, reviewed = d.alerts - (d.by_review.UNREVIEWED ?? 0);
  return <Page title="Overview" sub={`${dayLabel(d.start.slice(0, 10))} to ${dayLabel(d.end.slice(0, 10))}, simulated data the model was not trained on`}>
    <div className="kpis">
      {[["Transactions analysed", num(d.total), `${num(d.customers)} customers`],
        ["Suspicious transactions", num(d.alerts), `${pct(d.alerts / d.total, 2)} of all transactions`],
        ["Value flagged", inrShort(d.alert_value), `of ${inrShort(d.volume)} processed`],
        ["Critical alerts", num(d.by_risk.CRITICAL ?? 0), "probability of 90% or more"],
        ["Alerts reviewed", num(reviewed), `${num(d.by_review.CONFIRMED_FRAUD ?? 0)} confirmed as fraud`]].map(([l, v, s]) =>
        <div className="kpi" key={l}><span>{l}</span><b className="num">{v}</b><span>{s}</span></div>)}
    </div>
    <div className="grid g21">
      <Panel title="Alerts per day" sub="By risk band"><DailyAlerts rows={t.data.daily} /></Panel>
      <Panel title="Risk distribution" sub={`${num(d.by_risk.LOW ?? 0)} low-risk transactions not shown`}>
        <Bars rows={(["CRITICAL", "HIGH", "MEDIUM"] as Risk[]).map((r) => ({ label: <RiskTag risk={r} />, value: d.by_risk[r] ?? 0, text: num(d.by_risk[r] ?? 0), color: RISK_COLOR[r] }))} />
        <h2 style={{ margin: "22px 0 12px" }}>Closest fraud pattern</h2>
        <Bars rows={t.data.by_pattern.map((p) => ({ label: PATTERNS[p.pattern], value: p.alerts, text: num(p.alerts), title: `${inr(p.value)} flagged` }))} />
      </Panel>
    </div>
    <div className="grid g21">
      <Panel title="Review first" sub="Unreviewed alerts, highest probability first" action={<Link to="/transactions?alerts=1">All alerts</Link>}>
        {top.data ? <TxnTable rows={top.data.items} compact /> : <Pending error={top.error} retry={top.reload} />}
      </Panel>
      <Panel title="Payees with most alerts" sub="Possible mule accounts">
        {mules.data ? <div className="scroll"><table><thead><tr><th>Account</th><th className="r">Alerts</th><th className="r">Payers</th><th className="r">Value</th></tr></thead>
          <tbody>{mules.data.map((m) => <tr key={m.account_id}><td><Link to={`/transactions?alerts=1&q=${m.account_id}`}>{m.account_id}</Link></td><td className="r">{m.alerts}</td><td className="r">{m.counterparties}</td><td className="r">{inr(m.alert_value)}</td></tr>)}</tbody></table></div>
          : <Pending error={mules.error} retry={mules.reload} />}
      </Panel>
    </div>
  </Page>;
}

function Columns({ data, x, y, name, color, fmtX, fmtY }: { data: object[]; x: string; y: string; name: string; color: string; fmtX?: (v: any) => string; fmtY?: (v: number) => string }) {
  return <ResponsiveContainer width="100%" height={230}>
    <BarChart data={data} margin={{ left: -6, right: 4, top: 4 }}>
      <CartesianGrid vertical={false} stroke="var(--grid)" />
      <XAxis dataKey={x} tickFormatter={fmtX} minTickGap={18} {...axis} /><YAxis tickFormatter={fmtY} {...axis} axisLine={false} />
      <Tooltip cursor={{ fill: "var(--raised)" }} content={<Tip title={(l: any) => fmtX?.(l) ?? l} fmt={fmtY} />} />
      <Bar dataKey={y} name={name} fill={color} maxBarSize={22} radius={[4, 4, 0, 0]} isAnimationActive={false} />
    </BarChart></ResponsiveContainer>;
}

export function TrendsPage() {
  const { data: t, error, reload } = useApi<Trends>("/trends");
  if (!t) return <Page title="Trends"><Pending error={error} retry={reload} /></Page>;
  const hist = Array.from({ length: 19 }, (_, i) => ({ bin: `${(i + 1) * 5}%`, n: t.histogram.find((h) => h.bin === i + 1)?.n ?? 0 }));
  const near = t.histogram.find((h) => h.bin === 0)?.n ?? 0;
  const hour = (h: number) => `${String(h).padStart(2, "0")}:00`;
  return <Page title="Trends" sub="How volume and suspicion move through the monitored period">
    <div className="grid g2">
      <Panel title="Transactions per day"><Columns data={t.daily} x="day" y="total" name="Transactions" color="var(--s1)" fmtX={dayLabel} fmtY={num} /></Panel>
      <Panel title="Value flagged per day"><Columns data={t.daily} x="day" y="alert_value" name="Value" color="var(--s1)" fmtX={dayLabel} fmtY={inrShort} /></Panel>
      <Panel title="Alert rate by hour" sub="Share of each hour's transactions that were flagged">
        <Columns data={t.hourly.map((h) => ({ ...h, rate: h.alerts / h.total }))} x="hour" y="rate" name="Alert rate" color="var(--s1)" fmtX={hour} fmtY={(v) => pct(v, 1)} /></Panel>
      <Panel title="Fraud probability distribution" sub={`${num(near)} transactions below 5% are not shown`}>
        <Columns data={hist} x="bin" y="n" name="Transactions" color="var(--s1)" fmtX={(b) => `${b}+`} fmtY={num} /></Panel>
    </div>
    <div className="grid g2">
      <Panel title="By payment type"><div className="scroll"><table><thead><tr><th>Type</th><th className="r">Transactions</th><th className="r">Alerts</th><th className="r">Alert rate</th></tr></thead>
        <tbody>{t.by_type.map((r) => <tr key={r.channel + r.txn_type}><td>{r.channel} {r.txn_type}</td><td className="r">{num(r.total)}</td><td className="r">{num(r.alerts)}</td><td className="r">{pct(r.alerts / r.total, 2)}</td></tr>)}</tbody></table></div></Panel>
      <Panel title="By fraud pattern"><div className="scroll"><table><thead><tr><th>Closest pattern</th><th className="r">Alerts</th><th className="r">Value</th><th className="r">Average</th></tr></thead>
        <tbody>{t.by_pattern.map((r) => <tr key={r.pattern}><td>{PATTERNS[r.pattern]}</td><td className="r">{num(r.alerts)}</td><td className="r">{inr(r.value)}</td><td className="r">{inr(r.value / r.alerts)}</td></tr>)}</tbody></table></div></Panel>
    </div>
  </Page>;
}
