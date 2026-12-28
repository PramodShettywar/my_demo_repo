// Investigation assistant: chat with visible evidence and grounding status.
import { CheckCircle2, Send, TriangleAlert } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AgentReply, api, Health, useApi } from "./api";
import { Notice, Page } from "./ui";

interface Message { role: "user" | "assistant"; content: string; reply?: AgentReply; failed?: boolean }

const FOR_TXN = ["Why was this flagged?", "Show related transactions", "What should I do next?"];
const GENERAL = ["Which accounts look like mules?", "Show the top alerts", "How accurate is the model?"];

export function Evidence({ reply }: { reply: AgentReply }) {
  const g = reply.grounding;
  return <>
    <div className="meta">
      <span>{reply.mode === "llm" ? `Language model (${reply.model})` : "Rule-based answer"}</span>
      {g && (g.grounded
        ? <span><CheckCircle2 size={13} color="var(--good)" aria-hidden />IDs and amounts match the evidence</span>
        : <span><TriangleAlert size={13} color="var(--critical)" aria-hidden />Not found in evidence: {[...g.unverified_ids, ...g.unverified_amounts.map((a) => `INR ${a}`)].join(", ")}</span>)}
    </div>
    {reply.note && <p className="small muted">{reply.note}</p>}
    {reply.evidence.length > 0 && <details className="small muted"><summary>Evidence: {reply.evidence.length} {reply.evidence.length === 1 ? "lookup" : "lookups"}</summary>
      {reply.evidence.map((e, i) => <pre key={i}>{`${e.tool}(${JSON.stringify(e.input)})\n${JSON.stringify(e.result, null, 1)}`}</pre>)}
    </details>}
  </>;
}

export function Chat({ txnId, height }: { txnId?: string; height: string }) {
  const [log, setLog] = useState<Message[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => setLog([]), [txnId]);
  useEffect(() => { if (log.length) end.current?.scrollTo({ top: end.current.scrollHeight }); }, [log, busy]);

  async function send(q: string) {
    if (!q.trim() || busy) return;
    // Only completed exchanges are sent back as history.
    const history = log.filter((m, i) => !(m.failed || log[i + 1]?.failed)).slice(-10).map(({ role, content }) => ({ role, content: content.slice(0, 8000) }));
    setLog((l) => [...l, { role: "user", content: q }]);
    setText(""); setBusy(true);
    try {
      const reply = await api<AgentReply>("/agent/ask", { question: q, txn_id: txnId ?? null, history });
      setLog((l) => [...l, { role: "assistant", content: reply.answer, reply }]);
    } catch (e) {
      setLog((l) => [...l, { role: "assistant", content: `The assistant could not answer: ${(e as Error).message}`, failed: true }]);
    } finally { setBusy(false); }
  }

  return <div className="chat" style={{ height }}>
    <div className="log" ref={end} aria-live="polite">
      {!log.length && <p className="muted">{txnId ? `Ask about ${txnId}, its linked activity or what to do next.` : "Ask about a transaction, an account or the alert queue. Include an ID to look one up."}</p>}
      {log.map((m, i) => m.role === "user"
        ? <div key={i} className="msg user">{m.content}</div>
        : <div key={i} className="msg bot"><div className="md"><Markdown remarkPlugins={[remarkGfm]}>{m.content}</Markdown></div>{m.reply && <Evidence reply={m.reply} />}</div>)}
      {busy && <p className="muted" role="status">Looking up evidence…</p>}
    </div>
    <div className="chips">{(txnId ? FOR_TXN : GENERAL).map((s) => <button key={s} className="btn" disabled={busy} onClick={() => send(s)}>{s}</button>)}</div>
    <form className="ask" onSubmit={(e) => { e.preventDefault(); send(text); }}>
      <input aria-label="Question" placeholder="Ask a question" value={text} maxLength={2000} onChange={(e) => setText(e.target.value)} />
      <button className="btn primary" disabled={busy || !text.trim()}><Send size={14} aria-hidden />Ask</button>
    </form>
  </div>;
}

export function AssistantPage() {
  const { data } = useApi<Health>("/health");
  return <Page title="Investigation assistant" sub="Answers come from stored transactions and model output, with the lookups shown.">
    {data?.agent_mode === "deterministic" && <Notice>No language-model key is configured, so questions are matched to fixed lookups. Set <code>ANTHROPIC_API_KEY</code> on the server for free-form investigation.</Notice>}
    <section className="panel"><Chat height="min(68vh, 760px)" /></section>
  </Page>;
}
