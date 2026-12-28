"""Deterministic investigation assistant, used when no LLM credentials are configured.

It is not a language model: it routes a question by keyword to the same tools and fills templates
with what they return. Its answers are labelled as such in the API and the UI.
"""

import re

from ..explain.explainer import format_probability
from ..explain.patterns import PATTERNS
from .tools import Toolbox

TXN = re.compile(r"\b(T\d{7}|A[0-9A-F]{10})\b", re.IGNORECASE)
ACCOUNT = re.compile(r"\b([CX]\d{5})\b", re.IGNORECASE)
HELP = ("I could not match that to something I can look up. Try:\n"
        "- Why was T0350000 flagged?\n- Show related transactions\n- What should I do next?\n"
        "- Summarise account C00012\n- Which accounts look like mules?\n- How accurate is the model?")


def inr(x) -> str:
    """Rupee amount for display."""
    return f"INR {x or 0:,.0f}"


def _row(r: dict) -> str:
    risk = f"{r['risk']} {format_probability(r['probability'])}" if r["probability"] is not None else "not scored"
    return f"- {r['timestamp'].replace('T', ' ')} **{r['txn_id']}** {r['customer_id']} → {r['beneficiary_id']}, {inr(r['amount'])}, {risk}"


def explain(box: Toolbox, txn_id: str) -> str:
    """Why a transaction was or was not flagged."""
    d = box.run("get_transaction", {"txn_id": txn_id})
    a = d["assessment"]
    if a is None:
        return f"{d['transaction']['txn_id']}: {d['note']}"
    lines = [f"**{d['transaction']['txn_id']}**: {a['summary']}", "", "**What moved the score**"]
    lines += [f"- {c['label']}: {c['display_value']} ({'raises' if c['shap_value'] > 0 else 'lowers'} risk, {c['shap_value']:+.2f})"
              for c in a["top_drivers"][:6]]
    if a["patterns"]:
        lines += ["", "**Pattern evidence**"]
        lines += [f"- {p['label']}: {'; '.join(p['evidence'])}" for p in a["patterns"][:3]]
    status = d["transaction"]["review_status"]
    return "\n".join([*lines, "", f"Review status: {status}. {d['disclaimer']}"])


def related(box: Toolbox, txn_id: str) -> str:
    """Summary of linked activity."""
    d = box.run("find_related_transactions", {"txn_id": txn_id})
    if not d["count"]:
        return f"No transactions share a customer, payee or device with {d['txn_id']} within 72 hours."
    lines = [f"**{d['count']} linked transactions within 72 hours of {d['txn_id']}**"]
    lines += [f"- {k}: {v['count']} worth {inr(v['amount'])}, {v['alerts']} flagged" for k, v in d["by_link"].items()]
    return "\n".join([*lines, "", "**Highest risk first**", *(_row(r) for r in d["transactions"][:8])])


def next_steps(box: Toolbox, txn_id: str) -> str:
    """Recommended actions."""
    a = box.run("get_transaction", {"txn_id": txn_id})["assessment"]
    if a is None:
        return f"{txn_id} was never scored, so there is no recommendation."
    rec = a["recommendation"]
    return "\n".join([f"**{rec['priority']}** ({a['risk']}, {format_probability(a['fraud_probability'])})",
                      *(f"{i}. {s}" for i, s in enumerate(rec["steps"], 1)),
                      "", "These are recommendations. Nothing has been executed."])


def account(box: Toolbox, account_id: str) -> str:
    """Activity of one account."""
    d = box.run("get_account_summary", {"account_id": account_id})
    p, r = d["as_payer"], d["as_payee"]
    lines = [f"**Account {d['account_id']}**"]
    if p["n"]:
        lines.append(f"- Paid out: {p['n']} transactions worth {inr(p['total'])} to {p['payees']} payees "
                     f"from {p['devices']} devices; {p['alerts']} flagged")
    if r["n"]:
        lines.append(f"- Received: {r['n']} payments worth {inr(r['total'])} from {r['senders']} senders; {r['alerts']} flagged")
    alerts = box.run("search_alerts", {"account_or_device_id": account_id, "limit": 8})
    if alerts["total_matching"]:
        lines += ["", f"**Alerts involving this account ({alerts['total_matching']})**", *(_row(a) for a in alerts["alerts"])]
    return "\n".join(lines)


def portfolio(box: Toolbox) -> str:
    """Current picture across all alerts."""
    d = box.run("get_portfolio_overview", {})
    o = d["overview"]
    lines = [f"**{o['total']:,} transactions analysed, {o['alerts']:,} flagged** ({o['alerts'] / max(o['total'], 1):.2%}), "
             f"worth {inr(o['alert_value'])}", "", "**Alerts by closest pattern**"]
    lines += [f"- {PATTERNS[p['pattern']]}: {p['alerts']} worth {inr(p['value'])}" for p in d["alerts_by_pattern"]]
    lines += ["", "**Payee accounts with most alerts (possible mules)**"]
    lines += [f"- {a['account_id']}: {a['alerts']} alerts from {a['counterparties']} payers, {inr(a['alert_value'])}"
              for a in d["payees_with_most_alerts"]]
    return "\n".join([*lines, "", "Flags are predictions, not confirmed fraud."])


def performance(box: Toolbox) -> str:
    """Deployed model quality."""
    d = box.run("get_model_performance", {})
    m = d["test_metrics"]
    weak = min(d["recall_by_fraud_type"].items(), key=lambda kv: kv[1])
    return (f"**{d['model']}** on the {d['data']}:\n- PR-AUC {m['pr_auc']:.3f}\n"
            f"- Recall {m['recall']:.1%}, precision {m['precision']:.1%}\n"
            f"- False-positive rate {m['false_positive_rate']:.2%}\n- Weakest on {PATTERNS[weak[0]].lower()}: {weak[1]:.0%} caught")


def top_alerts(box: Toolbox) -> str:
    """Most suspicious transactions."""
    d = box.run("search_alerts", {"limit": 8})
    return "\n".join([f"**Top alerts of {d['total_matching']}**", *(_row(a) for a in d["alerts"])])


def answer(box: Toolbox, question: str, txn_id: str | None = None) -> str:
    """Route one question."""
    q = question.lower()
    named, acct = TXN.search(question), ACCOUNT.search(question)
    has = lambda *words: any(re.search(rf"\b{w}", q) for w in words)  # noqa: E731
    if acct and not named:
        return account(box, acct[1].upper())
    if has("accura", "precision", "recall", "performance", "reliable", "how good"):
        return performance(box)
    if not named and has("top ", "highest", "worst", "most suspicious", "biggest"):
        return top_alerts(box)
    if not named and has("overview", "overall", "portfolio", "mules", "accounts", "trend", "today", "all alerts"):
        return portfolio(box)
    tid = named[1].upper() if named else txn_id
    if tid:
        if has("next", "recommend", "should", "action", "steps"):
            return next_steps(box, tid)
        if has("related", "linked", "connect", "similar", "pattern", "device", "network", "other transactions"):
            return related(box, tid)
        if has("why", "explain", "flag", "reason", "suspicious", "score", "risk", "summar", "tell me") or named:
            return explain(box, tid)
        return HELP
    if has("mule", "pattern", "summar", "alert"):
        return portfolio(box)
    return HELP


def report(box: Toolbox, txn_id: str, narrative: str | None = None) -> str:
    """Complete investigation report in Markdown."""
    d = box.run("get_transaction", {"txn_id": txn_id})
    t, a = d["transaction"], d["assessment"]
    if a is None:
        return f"# Investigation report: {t['txn_id']}\n\n{d['note']}"
    bal = inr(t["account_balance"]) if t["account_balance"] is not None else "not supplied"
    out = [
        f"# Investigation report: {t['txn_id']}", "",
        f"> **Status: {t['review_status']}.** {d['disclaimer']}", "",
        "## 1. Summary", "", narrative or a["summary"], "",
        "## 2. Transaction", "", "| Field | Value |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in {
            "Time": t["timestamp"].replace("T", " "), "Amount": inr(t["amount"]), "Channel": f"{t['channel']} {t['txn_type']}",
            "Payer": t["customer_id"], "Payee": f"{t['beneficiary_id']} ({t['beneficiary_type'].lower()})",
            "Device": t["device_id"], "City": t["city"], "Balance before": bal,
            "Fraud probability": f"{format_probability(a['fraud_probability'])} (alert threshold {a['alert_threshold']:.1%})", "Risk": a["risk"],
        }.items()), "",
        "## 3. Why the model scored it this way", "", "| Factor | Observed | SHAP (log-odds) |", "|---|---|---|",
        *(f"| {c['label']} | {c['display_value']} | {c['shap_value']:+.2f} |" for c in a["top_drivers"]), "",
        "## 4. Matching fraud patterns", "",
        *([f"- **{p['label']}** (strength {p['strength']:.2f}): {'; '.join(p['evidence'])}" for p in a["patterns"]]
          or ["No known pattern matched."]), "",
        "## 5. Related activity", "", related(box, txn_id), "",
        "## 6. Payer and payee", "", account(box, t["customer_id"]),
    ]
    if t["beneficiary_type"] == "ACCOUNT":
        out += ["", account(box, t["beneficiary_id"])]
    out += ["", "## 7. Recommended next steps", "", next_steps(box, txn_id), "", "## 8. Analyst decisions", "",
            *([f"- {r['created_at']} {r['analyst']}: {r['status']}. {r['note']}" for r in d["reviews"]] or ["None recorded."])]
    return "\n".join(out) + "\n"
