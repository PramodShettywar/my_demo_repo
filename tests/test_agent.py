"""Investigation agent. The LLM is replaced by a scripted client; no network is used."""

from types import SimpleNamespace as NS

import anthropic
import pytest

from fraudshield.agent import grounding
from fraudshield.agent.assistant import InvestigationAgent
from fraudshield.agent.tools import TOOLS, Toolbox, ToolError
from fraudshield.service import FraudService


class FakeClaude:
    """Returns scripted responses and records every request."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def text(t, stop="end_turn"):
    return NS(stop_reason=stop, model="fake", content=[NS(type="text", text=t)])


def call(*uses):
    return NS(stop_reason="tool_use", model="fake",
              content=[NS(type="tool_use", id=f"u{i}", name=n, input=a) for i, (n, a) in enumerate(uses)])


@pytest.fixture(scope="module")
def service(platform):
    return FraudService(platform[0])


@pytest.fixture(scope="module")
def top(service):
    return service.store.search(alerts_only=True, sort="probability", limit=1)[0][0]


def agent(service, platform, *script):
    client = FakeClaude(*script)
    return InvestigationAgent(service, platform[0], client if script else None), client


# ------------------------------------------------------------------- LLM loop
def test_llm_loop_feeds_real_tool_results_back(service, platform, top):
    a, c = agent(service, platform,
                 call(("get_transaction", {"txn_id": top["txn_id"]}), ("find_related_transactions", {"txn_id": top["txn_id"]})),
                 text(f"{top['txn_id']} from {top['customer_id']} for INR {top['amount']:,.0f} is suspected fraud."))
    r = a.ask("Why was this flagged?", top["txn_id"])
    assert r["mode"] == "llm" and r["grounding"]["grounded"] and len(r["evidence"]) == 2
    results = c.calls[1]["messages"][-1]["content"]
    assert [b["tool_use_id"] for b in results] == ["u0", "u1"] and top["customer_id"] in results[0]["content"]
    assert top["txn_id"] in c.calls[0]["messages"][0]["content"]


def test_fabricated_evidence_is_flagged(service, platform, top):
    a, _ = agent(service, platform, call(("get_transaction", {"txn_id": top["txn_id"]})),
                 text(f"{top['txn_id']} links to T9999998 worth INR 123,456,789."))
    g = a.ask("Why?", top["txn_id"])["grounding"]
    assert not g["grounded"] and g["unverified_ids"] == ["T9999998"] and g["unverified_amounts"] == ["123,456,789"]


def test_tool_errors_are_returned_to_the_model(service, platform):
    a, c = agent(service, platform, call(("get_transaction", {"txn_id": "T9999999"}), ("drop_tables", {})), text("Not found."))
    a.ask("Explain T9999999")
    assert all(b["is_error"] for b in c.calls[1]["messages"][-1]["content"])


@pytest.mark.parametrize("failure", [
    anthropic.APIConnectionError(request=None), text("no", stop="refusal"), text("cut", stop="max_tokens"), text("  "),
])
def test_llm_failures_fall_back_and_say_so(service, platform, top, failure):
    a, _ = agent(service, platform, failure)
    r = a.ask("Why was this flagged?", top["txn_id"])
    assert r["mode"] == "deterministic" and "unavailable" in r["note"] and top["txn_id"] in r["answer"]


def test_loop_is_bounded(service, platform, top):
    n = platform[0].llm_max_steps
    a, c = agent(service, platform, *[call(("get_portfolio_overview", {}))] * n)
    assert a.ask("loop forever")["mode"] == "deterministic"
    assert len(c.calls) == n and c.calls[-1]["tool_choice"] == {"type": "none"}


def test_ungrounded_report_narrative_is_discarded(service, platform, top):
    a, _ = agent(service, platform, call(("get_transaction", {"txn_id": top["txn_id"]})), text("Linked to T9999998."))
    r = a.report(top["txn_id"])
    assert "T9999998" not in r["answer"] and r["mode"] == "deterministic" and "replaced" in r["note"]


# -------------------------------------------------------------- deterministic
@pytest.mark.parametrize(("question", "tool"), [
    ("Why was this flagged?", "get_transaction"), ("Show related transactions", "find_related_transactions"),
    ("What should I do next?", "get_transaction"), ("Which accounts look like mules?", "get_portfolio_overview"),
    ("How accurate is the model?", "get_model_performance"), ("Show the top alerts", "search_alerts"),
])
def test_deterministic_answers_are_grounded(service, platform, top, question, tool):
    r = agent(service, platform)[0].ask(question, top["txn_id"])
    assert r["mode"] == "deterministic" and r["evidence"][0]["tool"] == tool and r["grounding"]["grounded"], r


def test_deterministic_account_question(service, platform, top):
    r = agent(service, platform)[0].ask(f"Summarise account {top['customer_id'].lower()}")
    assert top["customer_id"] in r["answer"] and r["grounding"]["grounded"]


def test_unknown_questions_and_ids_are_admitted(service, platform):
    a = agent(service, platform)[0]
    assert "could not match" in a.ask("What is the weather?")["answer"]
    r = a.ask("Why was T9999999 flagged?")
    assert "no transaction" in r["answer"] and r["evidence"] == []


def test_report_is_complete_and_grounded(service, platform, top):
    r = agent(service, platform)[0].report(top["txn_id"])
    for s in ("1. Summary", "3. Why the model", "5. Related activity", "7. Recommended", "not confirmed fraud"):
        assert s in r["answer"]
    assert r["grounding"]["grounded"], r["grounding"]


def test_history_transactions_have_no_score(service, platform):
    with service.store.connect() as con:
        tid = con.execute("SELECT txn_id FROM transactions WHERE probability IS NULL LIMIT 1").fetchone()[0]
    a = agent(service, platform)[0]
    assert "never scored" in a.ask(f"Why was {tid} flagged?")["answer"] and "never scored" in a.report(tid)["answer"]


# ----------------------------------------------------------------------- tools
@pytest.mark.parametrize(("name", "args"), [
    ("get_transaction", {}), ("get_transaction", {"txn_id": 5}), ("get_transaction", {"txn_id": "T1", "x": 1}),
    ("find_related_transactions", {"txn_id": "T1", "hours": 100_000}), ("search_alerts", {"risk": "LOW"}),
    ("search_alerts", {"limit": True}), ("get_transaction", {"txn_id": " "}),
])
def test_tool_arguments_are_validated(service, name, args):
    with pytest.raises(ToolError):
        Toolbox(service).run(name, args)


def test_no_tool_exposes_ground_truth(service, top):
    box = Toolbox(service)
    for t in TOOLS:
        args = {"txn_id": top["txn_id"]} if "txn_id" in t["input_schema"]["required"] else \
               {"account_id": top["customer_id"]} if t["input_schema"]["required"] else {}
        assert "is_fraud" not in str(box.run(t["name"], args))


def test_grounding_ignores_ids_that_only_appear_in_tool_inputs():
    ev = [{"tool": "x", "input": {"txn_id": "T1234567"}, "result": {"n": 0}}]
    assert grounding.check("T1234567 is bad", ev)["unverified_ids"] == ["T1234567"]
