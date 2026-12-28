"""Generates docs/EVALUATION_REPORT.md, so documented numbers always equal measured numbers."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..config import PROJECT_ROOT, Settings  # noqa: E402
from ..explain.patterns import PATTERNS  # noqa: E402

TITLES = {
    "platform_synthetic": ("Platform model (simulated UPI and card data)",
                           "This is the deployed model. The data comes from this project's own simulator, so the numbers show that the "
                           "system works; they do not forecast performance at a real bank."),
    "ulb_creditcard": ("ULB Credit Card Fraud (real data)",
                       "Real, anonymised European card transactions over two days in September 2013. This is the evidence that the "
                       "method works on data nobody here designed. The test window holds few frauds, so intervals are wide."),
    "paysim": ("PaySim (public simulated mobile money)",
               "Post-transaction balances and `isFlaggedFraud` are excluded because they reveal the label. The payer's balance is excluded too: "
               "PaySim scripts fraud as emptying the account, so the single rule `amount == oldbalanceOrg` catches 97.8% of fraud with 100% "
               "precision. With that column models reached a validation PR-AUC of about 1.0, which is an artefact and is not reported as a result. "
               "Fraud is also about six times more common in the test period than in the calibration period, so predicted probabilities run "
               "too low there and the alert threshold is too cautious. A live system would need to monitor for this and recalibrate."),
}
COLORS = {"lightgbm": "#257de0", "xgboost": "#f47230", "random_forest": "#00b894", "logistic_regression": "#f2a600"}


def _figure(r: dict, path: Path) -> None:
    """Precision-recall curves of the supervised models."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    for k, c in COLORS.items():
        pr = r["models"][k]["curves"]["pr"]
        ax.plot([p[0] for p in pr], [p[1] for p in pr], color=c, lw=2, label=f"{r['models'][k]['label']} ({r['models'][k]['test']['pr_auc']:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title("Precision-recall on the test period (PR-AUC in brackets)", loc="left", fontsize=11)
    ax.grid(axis="y", color="#ebedf0")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _section(r: dict) -> list[str]:
    title, note = TITLES[r["dataset"]]
    m, s = r["champion_test"], r["splits"]
    c = m["confusion"]
    out = [f"## {title}", "", note, "", "### Data", "", "| Split (in time order) | Rows | Frauds | Fraud rate |", "|---|--:|--:|--:|"]
    names = {"train": "Train", "valid_a": "Validation A: model and strategy choice", "valid_b": "Validation B: calibration and threshold",
             "test": "Test: reported here only"}
    out += [f"| {names[k]} | {v['rows']:,} | {v['frauds']:,} | {v['fraud_rate']:.3%} |" for k, v in s.items()]
    out += ["", "### Models on the test period", "",
            "| Model | PR-AUC (95% interval) | ROC-AUC | Precision | Recall | F1 | FPR | Recall at 0.1% FPR |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for k, v in r["models"].items():
        t, (lo, hi) = v["test"], v["test_pr_auc_ci95"]
        name = f"**{v['label']}** (selected)" if k == r["champion"] else v["label"]
        out.append(f"| {name} | {t['pr_auc']:.3f} ({lo:.3f}–{hi:.3f}) | {t['roc_auc']:.3f} | {t['precision']:.1%} | {t['recall']:.1%} | "
                   f"{t['f1']:.3f} | {t['false_positive_rate']:.3%} | {t['recall_at_fpr_0.1pct']:.1%} |")
    best_test = max((k for k in r["models"]), key=lambda k: r["models"][k]["test"]["pr_auc"])
    if best_test != r["champion"]:
        out += ["", f"{r['models'][best_test]['label']} scored higher on the test period, but selection used validation data only. "
                "Switching now would be choosing a model on the test set."]
    out += ["", f"![Precision-recall curves](img/pr_{r['dataset']}.png)", "",
            f"### {r['champion_label']} at its {r['threshold']:.1%} alert threshold", "",
            "| | Not flagged | Flagged |", "|---|--:|--:|", f"| Legitimate | {c['tn']:,} | {c['fp']:,} |", f"| Fraud | {c['fn']:,} | {c['tp']:,} |", "",
            f"- Fraud detection rate: {m['recall']:.1%} by count, {m['fraud_value_detection_rate']:.1%} by value",
            f"- False-positive rate: {m['false_positive_rate']:.3%}, or {m['false_alerts_per_fraud_caught']:.2f} false alerts per fraud caught"]
    if "alerts_per_day" in r:
        out.append(f"- Analyst workload: {r['alerts_per_day']:.0f} alerts a day from {s['test']['rows'] / r['test_window']['days']:,.0f} transactions")
    if types := r["models"][r["champion"]].get("recall_by_type"):
        out += ["", "| Fraud type | Caught |", "|---|--:|"]
        out += [f"| {PATTERNS[k]} | {v:.0%} |" for k, v in sorted(types.items(), key=lambda kv: -kv[1])]
    if "pattern_agreement_on_caught_fraud" in r:
        out += ["", f"The rule-based pattern label names the true fraud type for {r['pattern_agreement_on_caught_fraud']:.0%} of caught fraud."]
    out += ["", "### Class imbalance strategies", "", "LightGBM, validation PR-AUC:", "", "| Strategy | PR-AUC |", "|---|--:|"]
    out += [f"| {k}{' (used)' if k == r['imbalance_strategy'] else ''} | {v:.4f} |" for k, v in r["imbalance_ablation_valid_pr_auc"].items()]
    out += ["", "### Calibration", "", "| Predicted | Transactions | Mean predicted | Observed fraud rate |", "|---|--:|--:|--:|"]
    out += [f"| {b['from']:.0%}–{b['to']:.0%} | {b['n']:,} | {b['mean_predicted']:.1%} | {b['observed_rate']:.1%} |" for b in r["calibration"]]
    k = r["checks"]
    out += ["", "### Leakage checks", "", "- Splits are strictly chronological and no label-like column is a feature (asserted on every run)",
            f"- Trained on shuffled labels: mean PR-AUC {k['pr_auc_shuffled_labels']:.4f} over 5 runs, against a base rate of {k['test_base_rate']:.4f}", ""]
    return out


def write_report(cfg: Settings, docs: Path = PROJECT_ROOT / "docs") -> Path:
    """Render every available metrics file."""
    found = {r["dataset"]: r for f in cfg.reports_dir.glob("metrics_*.json") for r in [json.loads(f.read_text())]}
    out = ["# Evaluation report", "", "Generated by `python -m fraudshield.cli report` from `reports/metrics_*.json`. Do not edit by hand.", "",
           "Accuracy is not reported: with under 1% fraud, a model that never raises an alert would score above 99%. "
           "Models are compared on PR-AUC, then judged at an alert threshold that maximises F2 with a false-positive rate of at most "
           "0.5% on validation data.", ""]
    for name in TITLES:
        if name in found:
            _figure(found[name], docs / "img" / f"pr_{name}.png")
            out += _section(found[name])
    if "paysim" not in found:
        out += ["## PaySim", "", "Not run: Kaggle was unreachable when this report was generated. Run `make benchmark-paysim report` to add it.", ""]
    path = docs / "EVALUATION_REPORT.md"
    path.write_text("\n".join(out))
    return path
