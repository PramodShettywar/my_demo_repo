"""Read-only tools over real model output and stored transactions.

Both agent modes (LLM and deterministic) obtain every fact through this class, and every call is
recorded, so each answer ships with the evidence behind it.
"""

import json
from typing import Any

from ..service import DISCLAIMER, FraudService

_ID = {"type": "string", "minLength": 1, "maxLength": 40}


def _tool(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}


TOOLS = [
    _tool("get_transaction", "Transaction facts, model probability, risk band, SHAP drivers, matched fraud patterns, "
          "recommended steps and analyst reviews. Start here for any question about one transaction.", {"txn_id": _ID}, ["txn_id"]),
    _tool("find_related_transactions", "Transactions linked to one transaction by customer, payee, device or money flow "
          "(credits into the payer, onward payments from the payee), within a time window either side.",
          {"txn_id": _ID, "hours": {"type": "integer", "minimum": 1, "maximum": 720, "description": "Default 72"}}, ["txn_id"]),
    _tool("get_account_summary", "Lifetime activity of one customer or payee account: volumes, counterparties, devices, alerts.",
          {"account_id": _ID}, ["account_id"]),
    _tool("search_alerts", "List alerts, highest probability first, with optional filters.",
          {"risk": {"type": "string", "enum": ["MEDIUM", "HIGH", "CRITICAL"]},
           "pattern": {"type": "string", "enum": ["mule_activity", "account_takeover", "card_testing", "card_fraud",
                                                  "upi_scam", "unusual_behaviour"]},
           "account_or_device_id": _ID, "limit": {"type": "integer", "minimum": 1, "maximum": 25}}, []),
    _tool("get_portfolio_overview", "Totals for the monitored period: volumes, alerts by risk and pattern, review "
          "progress, and the payee accounts with most alerts (mule candidates).", {}, []),
    _tool("get_model_performance", "Held-out test metrics of the deployed model and its known weak spots by fraud type.", {}, []),
]
_FIELDS = ("txn_id", "timestamp", "customer_id", "channel", "txn_type", "amount", "beneficiary_id", "beneficiary_type",
           "device_id", "city", "probability", "risk", "pattern", "review_status")


class ToolError(ValueError):
    """A tool call that cannot be answered; the message is safe to show."""


class Toolbox:
    """Executes tools and keeps the evidence trail for one question."""

    def __init__(self, service: FraudService):
        self.service = service
        self.evidence: list[dict] = []

    def run(self, name: str, args: dict[str, Any]) -> dict:
        """Validate, execute and record one tool call."""
        spec = next((t for t in TOOLS if t["name"] == name), None)
        if spec is None:
            raise ToolError(f"unknown tool {name}")
        self._validate(spec["input_schema"], args)
        result = getattr(self, f"_{name}")(**args)
        self.evidence.append({"tool": name, "input": args, "result": result})
        return result

    @staticmethod
    def _validate(schema: dict, args: dict) -> None:
        """Minimal JSON-Schema check for the subset used above."""
        if not isinstance(args, dict):
            raise ToolError("arguments must be an object")
        if extra := set(args) - set(schema["properties"]):
            raise ToolError(f"unexpected arguments {sorted(extra)}")
        if absent := set(schema["required"]) - set(args):
            raise ToolError(f"missing arguments {sorted(absent)}")
        for k, v in args.items():
            s = schema["properties"][k]
            if s["type"] == "integer":
                if not isinstance(v, int) or isinstance(v, bool) or not s["minimum"] <= v <= s["maximum"]:
                    raise ToolError(f"{k} must be an integer from {s['minimum']} to {s['maximum']}")
            elif not isinstance(v, str) or not v.strip() or len(v) > 40:
                raise ToolError(f"{k} must be a short non-empty string")
            elif "enum" in s and v not in s["enum"]:
                raise ToolError(f"{k} must be one of {s['enum']}")

    # ------------------------------------------------------------------- tools
    def _get_transaction(self, txn_id: str) -> dict:
        d = self.service.detail(txn_id.strip().upper())
        if d is None:
            raise ToolError(f"no transaction {txn_id}")
        a = d["assessment"]
        if a is None:
            return {**d, "note": "Historical transaction from before the monitored window: it was never scored."}
        return {"transaction": d["transaction"], "reviews": d["reviews"], "assessment": {
            **{k: a[k] for k in ("fraud_probability", "risk", "is_alert", "alert_threshold", "summary", "patterns", "recommendation")},
            "top_drivers": [{k: c[k] for k in ("label", "display_value", "shap_value", "direction")}
                            for c in a["explanation"]["contributions"]]}, "disclaimer": DISCLAIMER}

    def _find_related_transactions(self, txn_id: str, hours: int = 72) -> dict:
        txn = self.service.store.get(txn_id.strip().upper())
        if txn is None:
            raise ToolError(f"no transaction {txn_id}")
        rows = self.service.store.related(txn, hours)
        by_link: dict[str, dict] = {}
        for r in rows:
            for link in r["links"]:
                b = by_link.setdefault(link, {"count": 0, "amount": 0.0, "alerts": 0})
                b["count"] += 1
                b["amount"] = round(b["amount"] + r["amount"], 2)
                b["alerts"] += r["risk"] not in (None, "LOW")
        return {"txn_id": txn["txn_id"], "window_hours_each_side": hours, "count": len(rows), "by_link": by_link,
                "transactions": [{**{k: r[k] for k in _FIELDS}, "links": r["links"]} for r in rows[:20]]}

    def _get_account_summary(self, account_id: str) -> dict:
        s = self.service.store.account_summary(account_id.strip().upper())
        if s is None:
            raise ToolError(f"no account {account_id}")
        return s

    def _search_alerts(self, risk=None, pattern=None, account_or_device_id=None, limit: int = 10) -> dict:
        rows, total = self.service.store.search(alerts_only=True, risk=(risk,) if risk else (), pattern=pattern,
                                                q=account_or_device_id, sort="probability", limit=limit)
        return {"total_matching": total, "alerts": [{k: r[k] for k in _FIELDS} for r in rows]}

    def _get_portfolio_overview(self) -> dict:
        s = self.service.store
        return {"overview": s.overview(), "alerts_by_pattern": s.trends()["by_pattern"],
                "payees_with_most_alerts": s.top_accounts("payee", 5)}

    def _get_model_performance(self) -> dict:
        r = self.service.metrics().get("platform_synthetic")
        if r is None:
            raise ToolError("no evaluation report available")
        return {"model": r["champion_label"], "data": "held-out final period of simulated transactions",
                "test_metrics": r["champion_test"], "recall_by_fraud_type": r["models"][r["champion"]]["recall_by_type"]}


def to_json(obj) -> str:
    """Compact, deterministic JSON for tool results."""
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
