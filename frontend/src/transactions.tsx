// Monitoring table, investigation page and live scoring.
import { Download, FileText } from "lucide-react";
import { type CSSProperties, useEffect, useState } from "react";
import Markdown from "react-markdown";
import { Link, useParams, useSearchParams } from "react-router-dom";
import remarkGfm from "remark-gfm";
import { AgentReply, api, Assessment, Contribution, Detail, inr, num, pct, PATTERNS, prob, ReviewStatus, STATUS, Txn, useApi, when } from "./api";
import { Chat, Evidence } from "./assistant";
import { Notice, Page, Panel, Pending, RISK_COLOR, RiskTag, TxnTable } from "./ui";

const PAGE = 25;

export function TransactionsPage() {
  // Filters live in the URL, so a view can be bookmarked or shared.
  const [sp, setSp] = useSearchParams();
  const get = (k: string) => sp.get(k) ?? "";
  const set = (k: string, v: string) => setSp((p) => { const n = new URLSearchParams(p); v ? n.set(k, v) : n.delete(k); if (k !== "page") n.delete("page"); return n; });
  const [q, setQ] = useState(get("q"));
  useEffect(() => setQ(get("q")), [sp]); // eslint-disable-line
  const page = Math.max(0, Number(get("page")) || 0), sort = get("sort") || (get("alerts") ? "probability" : "timestamp");
  const query = new URLSearchParams({ limit: String(PAGE), offset: String(page * PAGE), sort });
  if (get("alerts")) query.set("alerts_only", "true");
  for (const k of ["risk", "channel", "pattern", "status", "q"]) if (get(k)) query.set(k, get(k));
  const { data, error, reload } = useApi<{ items: Txn[]; total: number }>(`/transactions?${query}`);
  const pick = (k: string, label: string, options: [string, string][]) =>
    <select aria-label={label} value={get(k)} onChange={(e) => set(k, e.target.value)}><option value="">{label}: all</option>{options.map(([v, t]) => <option key={v} value={v}>{t}</option>)}</select>;
  return <Page title="Transactions" sub="Every scored transaction in the monitored period">
    <section className="panel stack">
      <div className="filters">
        <form onSubmit={(e) => { e.preventDefault(); set("q", q.trim()); }}><input aria-label="Search by ID" placeholder="Transaction, account or device ID" value={q} onChange={(e) => setQ(e.target.value)} size={30} /></form>
        {pick("risk", "Risk", [["CRITICAL", "Critical"], ["HIGH", "High"], ["MEDIUM", "Medium"], ["LOW", "Low"]])}
        {pick("channel", "Channel", [["UPI", "UPI"], ["CARD", "Card"]])}
        {pick("pattern", "Pattern", Object.entries(PATTERNS))}
        {pick("status", "Review", Object.entries(STATUS))}
        <select aria-label="Sort" value={sort} onChange={(e) => set("sort", e.target.value)}><option value="timestamp">Newest first</option><option value="probability">Highest probability</option><option value="amount">Largest amount</option></select>
        <label><input type="checkbox" checked={!!get("alerts")} onChange={(e) => set("alerts", e.target.checked ? "1" : "")} /> Alerts only</label>
        {[...sp.keys()].length > 0 && <button className="btn" onClick={() => setSp({})}>Clear</button>}
      </div>
      {data ? <TxnTable rows={data.items} /> : <Pending error={error} retry={reload} />}
      {data && data.total > 0 && <div className="filters" style={{ justifyContent: "space-between" }}>
        <span className="muted num">{num(page * PAGE + 1)}–{num(Math.min((page + 1) * PAGE, data.total))} of {num(data.total)}</span>
        <span className="filters"><button className="btn" disabled={!page} onClick={() => set("page", String(page - 1))}>Previous</button><button className="btn" disabled={(page + 1) * PAGE >= data.total} onClick={() => set("page", String(page + 1))}>Next</button></span>
      </div>}
    </section>
  </Page>;
}

/** Diverging SHAP bars: right raises risk, left lowers it. */
function Shap({ rows }: { rows: Contribution[] }) {
  const max = Math.max(...rows.map((r) => Math.abs(r.shap_value)), 1e-9);
  // Put the zero line at an edge when every contribution points the same way.
  const some = (up: boolean) => rows.some((r) => r.shap_value > 0 === up), both = some(true) && some(false);
  const zero = both ? 50 : some(true) ? 0 : 100, reach = both ? 36 : 82;
  return <div className="shap">{rows.map((r) => {
    const w = (Math.abs(r.shap_value) / max) * reach, up = r.shap_value > 0;
    return [<div key={r.feature}>{r.label}<div className="muted small">{r.display_value}</div></div>,
      <div key={r.feature + "b"} className="bar" style={{ "--zero": `${zero}%` } as CSSProperties}>
        <i style={{ width: `${w}%`, [up ? "left" : "right"]: `${up ? zero : 100 - zero}%`, background: up ? "var(--up)" : "var(--down)", borderRadius: up ? "0 4px 4px 0" : "4px 0 0 4px" }} />
        <em style={{ [up ? "left" : "right"]: `calc(${(up ? zero : 100 - zero) + w}% + 6px)` }}>{up ? "+" : "−"}{Math.abs(r.shap_value).toFixed(2)}</em>
      </div>];
  })}</div>;
}

export function AssessmentPanels({ a }: { a: Assessment }) {
  const at = a.alert_threshold * 100;
  return <>
    <section className="panel">
      <div style={{ display: "flex", gap: 18, alignItems: "flex-end", flexWrap: "wrap" }}><span className="score num">{prob(a.fraud_probability)}</span><div><RiskTag risk={a.risk} /><div className="muted">Predicted fraud probability</div></div></div>
      <div className="meter"><i style={{ width: `${Math.max(a.fraud_probability * 100, 1)}%`, background: RISK_COLOR[a.risk] }} /><u style={{ left: `${at}%` }} /><span style={{ left: `${at}%`, transform: "translateX(-50%)" }}>Alert threshold {pct(a.alert_threshold)}</span></div>
      <p style={{ marginBottom: 12 }}>{a.summary}</p>
      <Notice>{a.disclaimer}</Notice>
    </section>
    <Panel title="Why the model scored it this way" sub="SHAP contributions in log-odds. Right raises the score, left lowers it."><Shap rows={a.explanation.contributions} /></Panel>
    {a.is_alert && <div className="grid g2">
      <Panel title="Matching fraud patterns" sub="Rules that describe the alert; they do not set the score">
        {a.patterns.length ? <div className="stack" style={{ gap: 12 }}>{a.patterns.slice(0, 3).map((p) => <div key={p.pattern}><strong>{p.label}</strong><ul className="plain">{p.evidence.map((e) => <li key={e}>{e}</li>)}</ul></div>)}</div> : <p className="muted">No known pattern matched. The score comes from the model alone.</p>}
      </Panel>
      <Panel title="Recommended next steps" sub={a.recommendation.priority}><ol className="plain">{a.recommendation.steps.map((s) => <li key={s}>{s}</li>)}</ol></Panel>
    </div>}
  </>;
}

function ReviewPanel({ d, done }: { d: Detail; done: () => void }) {
  const [note, setNote] = useState(""), [err, setErr] = useState(""), [busy, setBusy] = useState(false);
  const submit = async (status: ReviewStatus) => {
    setBusy(true); setErr("");
    try { await api(`/transactions/${d.transaction.txn_id}/reviews`, { status, note }); setNote(""); done(); }
    catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  return <Panel title="Analyst decision" sub={`Current status: ${STATUS[d.transaction.review_status]}`}>
    <textarea aria-label="Review note" rows={2} style={{ width: "100%", resize: "vertical" }} placeholder="What did you find? (optional)" value={note} onChange={(e) => setNote(e.target.value)} />
    <div className="filters" style={{ marginTop: 8 }}>
      <button className="btn" disabled={busy} onClick={() => submit("IN_REVIEW")}>Start review</button>
      <button className="btn" disabled={busy} onClick={() => submit("FALSE_POSITIVE")}>False positive</button>
      <button className="btn primary" disabled={busy} onClick={() => submit("CONFIRMED_FRAUD")}>Confirm fraud</button>
    </div>
    {err && <p className="error" role="alert">{err}</p>}
    {d.reviews.length > 0 && <ul className="plain small" style={{ marginTop: 12 }}>{d.reviews.map((r, i) => <li key={i}>{STATUS[r.status]}, {new Date(r.created_at).toLocaleString("en-IN")}{r.note && `: ${r.note}`}</li>)}</ul>}
  </Panel>;
}

function Report({ id }: { id: string }) {
  const [r, setR] = useState<AgentReply>(), [err, setErr] = useState(""), [busy, setBusy] = useState(false);
  useEffect(() => { setR(undefined); setErr(""); }, [id]);
  const make = async () => { setBusy(true); setErr(""); try { setR(await api("/agent/report", { txn_id: id })); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); } };
  const save = () => { const url = URL.createObjectURL(new Blob([r!.answer], { type: "text/markdown" })); Object.assign(document.createElement("a"), { href: url, download: `investigation-${id}.md` }).click(); URL.revokeObjectURL(url); };
  return <Panel title="Investigation report" sub="Built from stored data and model output" action={<span className="filters">
    {r && <button className="btn" onClick={save}><Download size={14} aria-hidden />Download</button>}
    <button className="btn" disabled={busy} onClick={make}><FileText size={14} aria-hidden />{busy ? "Generating…" : r ? "Regenerate" : "Generate report"}</button></span>}>
    {err && <p className="error" role="alert">{err}</p>}
    {r ? <><div className="md" style={{ maxHeight: 520, overflow: "auto" }}><Markdown remarkPlugins={[remarkGfm]}>{r.answer}</Markdown></div><Evidence reply={r} /></> : !err && <p className="muted">Includes the facts, drivers, linked activity, account history and next steps.</p>}
  </Panel>;
}

export function TransactionPage() {
  const { id = "" } = useParams();
  const { data: d, error, reload } = useApi<Detail>(`/transactions/${id}`);
  const rel = useApi<{ items: Txn[] }>(`/transactions/${id}/related`);
  if (error || !d || d.transaction.txn_id !== id.toUpperCase()) return <Page title={id}><Pending error={error} retry={reload} /></Page>;
  const t = d.transaction;
  const facts: [string, string][] = [["Time", when(t.timestamp)], ["Type", `${t.channel} ${t.txn_type}`], ["Payer", t.customer_id], ["Payee", `${t.beneficiary_id} (${t.beneficiary_type.toLowerCase()})`],
    ["Device", t.device_id], ["City", t.city], ["Balance before", t.account_balance === null ? "Not supplied" : inr(t.account_balance)], ["Failed logins, 24 h", String(t.failed_logins_24h)],
    ["Last credential reset", t.hours_since_credential_reset === null ? "None on record" : `${num(Math.round(t.hours_since_credential_reset * 10) / 10)} h before`], ["Account age", `${num(t.account_age_days)} days`], ["Model", t.model_version ?? "Not scored"]];
  return <Page title={`${t.txn_id}: ${inr(t.amount)}`} sub={<>{t.customer_id} to {t.beneficiary_id}, {when(t.timestamp)}</>} action={<Link className="btn" to="/transactions?alerts=1">Alert queue</Link>}>
    <div className="grid g21">
      <div className="stack">
        {d.assessment ? <AssessmentPanels a={d.assessment} /> : <Notice>This transaction predates the monitored period and was never scored.</Notice>}
        <Panel title="Related transactions" sub="Same customer, payee, device or money trail, within 72 hours either side">{rel.data ? <TxnTable rows={rel.data.items.slice(0, 15)} links compact /> : <Pending error={rel.error} retry={rel.reload} />}</Panel>
        <Report id={t.txn_id} />
      </div>
      <div className="stack">
        <ReviewPanel d={d} done={reload} />
        <Panel title="Details"><dl className="facts">{facts.map(([k, v]) => [<dt key={k}>{k}</dt>, <dd key={k + "v"} className="num">{v}</dd>])}</dl></Panel>
        <Panel title="Ask the assistant"><Chat txnId={t.txn_id} height="440px" /></Panel>
      </div>
    </div>
  </Page>;
}

const PRESETS: Record<string, Record<string, string>> = {
  "Everyday grocery payment": { channel: "UPI", txn_type: "P2M", amount: "420", beneficiary_id: "M00012", beneficiary_type: "MERCHANT", merchant_category: "grocery", device_id: "UNKNOWN", city: "UNKNOWN", account_balance: "42000", failed_logins_24h: "0", hours_since_credential_reset: "" },
  "Account takeover": { channel: "UPI", txn_type: "P2P", amount: "45000", beneficiary_id: "X99999", beneficiary_type: "ACCOUNT", merchant_category: "none", device_id: "D999999", city: "Delhi", account_balance: "50000", failed_logins_24h: "5", hours_since_credential_reset: "0.4" },
  "Overseas card purchase": { channel: "CARD", txn_type: "ECOM", amount: "18500", beneficiary_id: "M00100", beneficiary_type: "MERCHANT", merchant_category: "electronics", device_id: "D999998", city: "London", account_balance: "60000", failed_logins_24h: "0", hours_since_credential_reset: "" },
  "Collect request from a stranger": { channel: "UPI", txn_type: "COLLECT", amount: "9500", beneficiary_id: "X99998", beneficiary_type: "ACCOUNT", merchant_category: "none", device_id: "UNKNOWN", city: "UNKNOWN", account_balance: "22000", failed_logins_24h: "0", hours_since_credential_reset: "" },
};

export function ScorePage() {
  const [f, setF] = useState<Record<string, string>>({ customer_id: "C00042", ...PRESETS["Account takeover"] });
  const [commit, setCommit] = useState(false), [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const [res, setRes] = useState<{ transaction: Txn; assessment: Assessment; committed: boolean }>();
  const upd = (k: string, v: string) => setF((p) => ({ ...p, [k]: v }));
  const optional = (v: string) => (v.trim() === "" ? null : Number(v));
  const go = async () => {
    setBusy(true); setErr("");
    try {
      setRes(await api("/predictions", { commit, transaction: { ...f, amount: Number(f.amount), failed_logins_24h: Number(f.failed_logins_24h), account_balance: optional(f.account_balance), hours_since_credential_reset: optional(f.hours_since_credential_reset) } }));
    } catch (e) { setErr((e as Error).message); setRes(undefined); } finally { setBusy(false); }
  };
  const field = (k: string, label: string, type = "text") => <label className="field">{label}<input type={type} step="any" value={f[k]} onChange={(e) => upd(k, e.target.value)} /></label>;
  const pick = (k: string, label: string, opts: string[], after?: (v: string) => void) => <label className="field">{label}<select value={f[k]} onChange={(e) => { upd(k, e.target.value); after?.(e.target.value); }}>{opts.map((o) => <option key={o}>{o}</option>)}</select></label>;
  return <Page title="Score a payment" sub="Runs the live model against the customer's own history">
    <div className="grid" style={{ alignItems: "start", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 420px), 1fr))" }}>
      <Panel title="Payment">
        <div className="chips" style={{ marginTop: 0 }}>{Object.keys(PRESETS).map((p) => <button key={p} className="btn" onClick={() => setF((x) => ({ customer_id: x.customer_id, ...PRESETS[p] }))}>{p}</button>)}</div>
        <form className="form" onSubmit={(e) => { e.preventDefault(); go(); }}>
          {field("customer_id", "Customer ID (C00000 to C04999)")}{field("amount", "Amount (INR)", "number")}
          {pick("channel", "Channel", ["UPI", "CARD"], (v) => upd("txn_type", v === "UPI" ? "P2P" : "ECOM"))}{pick("txn_type", "Type", f.channel === "UPI" ? ["P2P", "P2M", "COLLECT"] : ["POS", "ECOM", "ATM"])}
          {field("beneficiary_id", "Payee ID")}{pick("beneficiary_type", "Payee type", ["ACCOUNT", "MERCHANT"])}
          {field("device_id", "Device ID")}{field("city", "City")}
          {field("account_balance", "Balance before (INR)", "number")}{field("failed_logins_24h", "Failed logins, 24 h", "number")}
          {field("hours_since_credential_reset", "Hours since credential reset", "number")}{field("merchant_category", "Merchant category")}
          <label style={{ gridColumn: "1 / -1" }}><input type="checkbox" checked={commit} onChange={(e) => setCommit(e.target.checked)} /> Save it and update this customer's history</label>
          <button className="btn primary" disabled={busy}>{busy ? "Scoring…" : "Score payment"}</button>
        </form>
        {err && <p className="error" role="alert" style={{ marginTop: 10 }}>{err}</p>}
      </Panel>
      <div className="stack">{res ? <><AssessmentPanels a={res.assessment} />{res.committed && <Link to={`/transactions/${res.transaction.txn_id}`}>Open {res.transaction.txn_id}</Link>}</> : <Panel title="Result"><p className="muted">Choose an example or edit the fields, then score the payment.</p></Panel>}</div>
    </div>
  </Page>;
}
