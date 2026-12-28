// Typed client for the FraudShield REST API.
import { useCallback, useEffect, useState } from "react";

export type Risk = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type ReviewStatus = "UNREVIEWED" | "IN_REVIEW" | "CONFIRMED_FRAUD" | "FALSE_POSITIVE";

export interface Txn {
  txn_id: string; timestamp: string; customer_id: string; channel: string; txn_type: string; amount: number;
  beneficiary_id: string; beneficiary_type: string; merchant_category: string; device_id: string; city: string;
  account_balance: number | null; failed_logins_24h: number; hours_since_credential_reset: number | null;
  account_age_days: number; source: string; probability: number | null; risk: Risk | null; pattern: string | null;
  model_version: string | null; review_status: ReviewStatus; links?: string[];
}
export interface Contribution {
  feature: string; label: string; display_value: string; shap_value: number; direction: string;
}
export interface Assessment {
  fraud_probability: number; risk: Risk; is_alert: boolean; alert_threshold: number; model_version: string;
  pattern: string | null; patterns: { pattern: string; label: string; strength: number; evidence: string[] }[];
  summary: string; explanation: { base_value: number; contributions: Contribution[] };
  recommendation: { priority: string; steps: string[] }; disclaimer: string;
}
export interface Review { status: ReviewStatus; note: string; analyst: string; created_at: string }
export interface Detail { transaction: Txn; assessment: Assessment | null; reviews: Review[] }
export interface Overview {
  total: number; alerts: number; volume: number; alert_value: number; customers: number; start: string; end: string;
  by_risk: Partial<Record<Risk, number>>; by_review: Partial<Record<ReviewStatus, number>>;
}
export interface Trends {
  daily: { day: string; total: number; alerts: number; critical: number; high: number; medium: number; alert_value: number }[];
  hourly: { hour: number; total: number; alerts: number }[];
  by_type: { channel: string; txn_type: string; total: number; alerts: number }[];
  by_pattern: { pattern: string; alerts: number; value: number }[];
  histogram: { bin: number; n: number }[];
}
export interface TestMetrics {
  pr_auc: number; roc_auc: number; precision: number; recall: number; f1: number; false_positive_rate: number;
  "recall_at_fpr_0.1pct": number; false_alerts_per_fraud_caught: number; fraud_value_detection_rate: number;
  confusion: { tn: number; fp: number; fn: number; tp: number }; threshold: number;
}
export interface ModelResult {
  label: string; kind: "supervised" | "anomaly"; valid_pr_auc: number; test: TestMetrics; test_pr_auc_ci95: [number, number];
  curves: { pr: [number, number][]; roc: [number, number][] }; recall_by_type?: Record<string, number>;
}
export interface Report {
  dataset: string; champion: string; champion_label: string; threshold: number; imbalance_strategy: string;
  imbalance_ablation_valid_pr_auc: Record<string, number>;
  splits: Record<string, { rows: number; frauds: number; fraud_rate: number }>;
  checks: { pr_auc_shuffled_labels: number; test_base_rate: number };
  calibration: { from: number; to: number; n: number; mean_predicted: number; observed_rate: number }[];
  models: Record<string, ModelResult>; champion_test: TestMetrics;
  feature_importance?: { feature: string; label: string; mean_abs_shap: number }[];
}
export interface AgentReply {
  answer: string; mode: "llm" | "deterministic"; model: string | null; note: string | null;
  evidence: { tool: string; input: Record<string, unknown>; result: unknown }[];
  grounding: { grounded: boolean; ids_verified: number; unverified_ids: string[]; unverified_amounts: string[] } | null;
}
export interface Health {
  status: string; detail: string | null; model_version: string | null; alert_threshold: number | null;
  agent_mode: string | null; clock: string | null;
}

/** Fetch JSON and turn API errors into readable messages. */
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(`/api/v1${path}`, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => null);
  if (!r.ok) {
    const d = data?.detail;
    throw new Error(Array.isArray(d) ? d.map((e) => `${e.loc?.slice(-1)}: ${e.msg}`).join("; ") : d ?? `Request failed (${r.status})`);
  }
  return data as T;
}

/** Load a resource; ignores responses that arrive after the path has changed. */
export function useApi<T>(path: string) {
  const [state, set] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    set((s) => ({ ...s, loading: true, error: undefined }));
    api<T>(path).then((data) => live && set({ data, loading: false }), (e) => live && set({ error: e.message, loading: false }));
    return () => { live = false; };
  }, [path, tick]);
  return { ...state, reload: useCallback(() => setTick((t) => t + 1), []) };
}

// ---- formatting
export const num = (x: number) => x.toLocaleString("en-IN");
export const inr = (x: number) => `₹${Math.round(x).toLocaleString("en-IN")}`;
export const inrShort = (x: number) =>
  x >= 1e7 ? `₹${(x / 1e7).toFixed(2)} Cr` : x >= 1e5 ? `₹${(x / 1e5).toFixed(1)} L` : inr(x);
export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
/** Probability that never claims certainty. */
export const prob = (p: number) => (p > 0.999 ? ">99.9%" : p < 0.001 ? "<0.1%" : pct(p));
export const when = (ts: string) =>
  new Date(ts).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
export const dayLabel = (d: string) => new Date(`${d}T00:00`).toLocaleDateString("en-IN", { day: "numeric", month: "short" });

export const PATTERNS: Record<string, string> = {
  mule_activity: "Mule account activity", account_takeover: "Account takeover", card_testing: "Card testing / velocity",
  card_fraud: "Card-not-present", upi_scam: "UPI payment scam", unusual_behaviour: "Unusual behaviour",
};
export const STATUS: Record<ReviewStatus, string> = {
  UNREVIEWED: "Unreviewed", IN_REVIEW: "In review", CONFIRMED_FRAUD: "Confirmed fraud", FALSE_POSITIVE: "False positive",
};
