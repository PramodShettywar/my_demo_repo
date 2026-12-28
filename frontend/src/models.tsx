// Model performance on held-out data, for the platform and the public benchmarks.
import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { num, pct, PATTERNS, Report, useApi } from "./api";
import { axis, Bars, Legend, Notice, Page, Panel, Pending, Tip } from "./ui";

const DATASETS: Record<string, [string, string]> = {
  platform_synthetic: ["Platform (simulated UPI and cards)", "This is the deployed model. The data is simulated, so treat these figures as a demonstration, not a forecast of live performance."],
  ulb_creditcard: ["ULB Credit Card (real)", "Real, anonymised European card transactions from 2013. The test period holds few frauds, so the confidence intervals are wide."],
  paysim: ["PaySim (simulated mobile money)", "Public simulated data. The payer balance is withheld from the models, because PaySim fraud nearly always empties the account and would be trivial to spot."],
};
const COLORS: Record<string, string> = { lightgbm: "var(--s1)", xgboost: "var(--s2)", random_forest: "var(--s3)", logistic_regression: "var(--s4)" };
const STRATEGY: Record<string, string> = { none: "No rebalancing", class_weight: "Class weights", undersample: "Undersampling", smote: "SMOTE" };

export function ModelsPage() {
  const { data, error, reload } = useApi<Record<string, Report>>("/models");
  const [pick, setPick] = useState("platform_synthetic");
  if (!data) return <Page title="Model performance"><Pending error={error} retry={reload} /></Page>;
  const r = data[pick] ?? Object.values(data)[0];
  if (!r) return <Page title="Model performance"><Notice>No evaluation reports found. Run <code>python -m fraudshield.cli build</code>.</Notice></Page>;
  const champ = r.models[r.champion], m = r.champion_test, c = m.confusion;
  const curveKeys = Object.keys(COLORS).filter((k) => r.models[k]);
  const pr = champ.curves.pr.map(([x], i) => ({ x, ...Object.fromEntries(curveKeys.map((k) => [k, r.models[k].curves.pr[i][1]])) }));
  return <Page title="Model performance" sub={`${r.champion_label} was chosen on validation data. All figures below are from the later, held-out test period.`}
    action={<select aria-label="Dataset" value={r.dataset} onChange={(e) => setPick(e.target.value)}>{Object.keys(DATASETS).filter((k) => data[k]).map((k) => <option key={k} value={k}>{DATASETS[k][0]}</option>)}</select>}>
    <Notice>{DATASETS[r.dataset]?.[1]}</Notice>
    <div className="kpis">{[["PR-AUC", champ.test.pr_auc.toFixed(3), `95% interval ${champ.test_pr_auc_ci95.map((v) => v.toFixed(3)).join(" to ")}`],
      ["Fraud detected (recall)", pct(m.recall), `${num(c.tp)} of ${num(c.tp + c.fn)} frauds`], ["Precision", pct(m.precision), `${m.false_alerts_per_fraud_caught.toFixed(2)} false alerts per fraud caught`],
      ["False-positive rate", pct(m.false_positive_rate, 2), `${num(c.fp)} of ${num(c.fp + c.tn)} legitimate`], ["Fraud value detected", pct(m.fraud_value_detection_rate), "share of the fraudulent amount"]]
      .map(([l, v, s]) => <div className="kpi" key={l}><span>{l}</span><b className="num">{v}</b><span>{s}</span></div>)}</div>
    <Panel title="Model comparison" sub="Each model uses its own alert threshold, set on validation data under the same false-positive cap">
      <div className="scroll"><table><thead><tr><th>Model</th><th>Approach</th><th className="r">PR-AUC</th><th className="r">95% interval</th><th className="r">ROC-AUC</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">F1</th><th className="r">False-positive rate</th><th className="r">Recall at 0.1% FPR</th></tr></thead>
        <tbody>{Object.entries(r.models).map(([k, v]) => <tr key={k} className={k === r.champion ? "best" : ""}><td>{v.label}{k === r.champion && <> <span className="muted">(selected)</span></>}</td><td>{v.kind === "supervised" ? "Supervised" : "Anomaly detection"}</td>
          <td className="r">{v.test.pr_auc.toFixed(3)}</td><td className="r">{v.test_pr_auc_ci95.map((x) => x.toFixed(3)).join("–")}</td><td className="r">{v.test.roc_auc.toFixed(3)}</td><td className="r">{pct(v.test.precision)}</td><td className="r">{pct(v.test.recall)}</td><td className="r">{v.test.f1.toFixed(3)}</td><td className="r">{pct(v.test.false_positive_rate, 3)}</td><td className="r">{pct(v.test["recall_at_fpr_0.1pct"])}</td></tr>)}</tbody></table></div>
    </Panel>
    <div className="grid g21">
      <Panel title="Precision and recall trade-off" sub="Supervised models. Higher and further right is better.">
        <Legend items={curveKeys.map((k) => [r.models[k].label, COLORS[k]])} />
        <ResponsiveContainer width="100%" height={330}><LineChart data={pr} margin={{ left: -14, right: 10, top: 4, bottom: 14 }}>
          <CartesianGrid stroke="var(--grid)" vertical={false} /><XAxis dataKey="x" type="number" domain={[0, 1]} ticks={[0, .25, .5, .75, 1]} tickFormatter={(v) => pct(v, 0)} {...axis} label={{ value: "Recall", position: "bottom", offset: 0, fill: "var(--ink-2)", fontSize: 12 }} />
          <YAxis domain={[0, 1]} ticks={[0, .25, .5, .75, 1]} tickFormatter={(v) => pct(v, 0)} {...axis} axisLine={false} />
          <Tooltip content={<Tip title={(x: number) => `Recall ${pct(x, 0)}`} fmt={(v: number) => pct(v)} />} />
          {curveKeys.map((k) => <Line key={k} dataKey={k} name={r.models[k].label} stroke={COLORS[k]} strokeWidth={2} dot={false} isAnimationActive={false} />)}
        </LineChart></ResponsiveContainer>
      </Panel>
      <Panel title="Confusion matrix" sub={`At the ${pct(r.threshold)} alert threshold`}>
        <div className="cm"><span /><span>Not flagged</span><span>Flagged</span>
          <span>Legitimate</span><div className="cell"><b className="num">{num(c.tn)}</b>correctly passed</div><div className="cell"><b className="num">{num(c.fp)}</b>false alerts</div>
          <span>Fraud</span><div className="cell"><b className="num">{num(c.fn)}</b>missed</div><div className="cell"><b className="num">{num(c.tp)}</b>caught</div></div>
        <h2 style={{ margin: "20px 0 10px" }}>Class imbalance handling</h2>
        <Bars rows={Object.entries(r.imbalance_ablation_valid_pr_auc).map(([k, v]) => ({ label: STRATEGY[k] + (k === r.imbalance_strategy ? " (used)" : ""), value: v, text: v.toFixed(3) }))} />
        <p className="small muted" style={{ marginTop: 8 }}>Validation PR-AUC with LightGBM</p>
      </Panel>
    </div>
    <div className="grid g2">
      {champ.recall_by_type && <Panel title="Detection by fraud type" sub="Share of each type caught in the test period">
        <Bars rows={Object.entries(champ.recall_by_type).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: PATTERNS[k], value: v, text: pct(v, 0) }))} /></Panel>}
      {r.feature_importance && <Panel title="Most influential features" sub="Mean absolute SHAP value, over all alerts and a random sample">
        <Bars rows={r.feature_importance.slice(0, 10).map((f) => ({ label: f.label, value: f.mean_abs_shap, text: f.mean_abs_shap.toFixed(2) }))} /></Panel>}
      <Panel title="Calibration" sub="Whether a stated probability matches how often fraud really occurred"><div className="scroll"><table><thead><tr><th>Predicted range</th><th className="r">Transactions</th><th className="r">Mean predicted</th><th className="r">Actual fraud rate</th></tr></thead>
        <tbody>{r.calibration.map((b) => <tr key={b.from}><td>{pct(b.from, 0)} to {pct(b.to, 0)}</td><td className="r">{num(b.n)}</td><td className="r">{pct(b.mean_predicted)}</td><td className="r">{pct(b.observed_rate)}</td></tr>)}</tbody></table></div></Panel>
      <Panel title="Data splits and leakage check" sub="Splits follow time order: the future is never used to predict the past"><div className="scroll"><table><thead><tr><th>Split</th><th className="r">Transactions</th><th className="r">Frauds</th><th className="r">Fraud rate</th></tr></thead>
        <tbody>{Object.entries(r.splits).map(([k, s]) => <tr key={k}><td>{{ train: "Training", valid_a: "Validation A (model choice)", valid_b: "Validation B (threshold)", test: "Test" }[k]}</td><td className="r">{num(s.rows)}</td><td className="r">{num(s.frauds)}</td><td className="r">{pct(s.fraud_rate, 2)}</td></tr>)}</tbody></table></div>
        <p className="small muted" style={{ marginTop: 10 }}>Trained on shuffled labels, the same pipeline scores a PR-AUC of {r.checks.pr_auc_shuffled_labels.toFixed(4)} against a base rate of {r.checks.test_base_rate.toFixed(4)}, so nothing is learnt without real labels.</p></Panel>
    </div>
  </Page>;
}
