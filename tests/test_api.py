"""REST API behaviour, including invalid input."""

import pytest
from fastapi.testclient import TestClient

from fraudshield.api.main import create_app
from fraudshield.config import Settings

V = "/api/v1"
TAKEOVER = {"channel": "UPI", "txn_type": "P2P", "amount": 45000, "beneficiary_id": "X99999", "beneficiary_type": "ACCOUNT",
            "device_id": "D999999", "city": "Delhi", "account_balance": 50000, "failed_logins_24h": 5,
            "hours_since_credential_reset": 0.4}


def payload(customer="C00001", commit=False, **kw):
    return {"transaction": {"customer_id": customer, **TAKEOVER, **kw}, "commit": commit}


def test_health(client):
    h = client.get(f"{V}/health").json()
    assert h["status"] == "ready" and h["agent_mode"] == "deterministic" and 0 < h["alert_threshold"] < 1


def test_unbuilt_platform_reports_503(tmp_path):
    cfg = Settings(_env_file=None, artifacts_dir=tmp_path, frontend_dist=tmp_path)
    with TestClient(create_app(cfg)) as c:
        assert c.get(f"{V}/health").json()["status"] == "not_built"
        r = c.get(f"{V}/overview")
        assert r.status_code == 503 and "build" in r.json()["detail"]


def test_overview_and_trends_agree(client, platform):
    o, t = client.get(f"{V}/overview").json(), client.get(f"{V}/trends").json()
    assert sum(o["by_risk"].values()) == o["total"] == sum(d["total"] for d in t["daily"]) == sum(h["n"] for h in t["histogram"])
    assert o["alerts"] == sum(p["alerts"] for p in t["by_pattern"]) == sum(d["alerts"] for d in t["daily"])
    assert o["total"] >= platform[1]["splits"]["test"]["rows"]


def test_listing_filters_sorts_and_pages(client):
    r = client.get(f"{V}/transactions", params={"alerts_only": True, "sort": "probability", "limit": 5}).json()
    probs = [i["probability"] for i in r["items"]]
    assert probs == sorted(probs, reverse=True) and all(i["risk"] != "LOW" for i in r["items"])
    second = client.get(f"{V}/transactions", params={"alerts_only": True, "sort": "probability", "limit": 5, "offset": 5}).json()
    assert not {i["txn_id"] for i in r["items"]} & {i["txn_id"] for i in second["items"]}
    cards = client.get(f"{V}/transactions", params={"channel": "CARD", "min_amount": 5000}).json()["items"]
    assert cards and all(i["channel"] == "CARD" and i["amount"] >= 5000 for i in cards)


def test_search_text_is_not_sql(client):
    r = client.get(f"{V}/transactions", params={"q": "' OR 1=1 --"})
    assert r.status_code == 200 and r.json()["total"] == 0


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 9999}, {"offset": -1}, {"sort": "amount; DROP TABLE x"}, {"risk": "HUGE"}])
def test_bad_query_parameters(client, params):
    assert client.get(f"{V}/transactions", params=params).status_code == 422


def test_alert_detail_has_everything_an_analyst_needs(client, alert):
    d = client.get(f"{V}/transactions/{alert['txn_id']}").json()
    a = d["assessment"]
    assert a["is_alert"] and a["fraud_probability"] == alert["probability"] >= a["alert_threshold"]
    assert a["explanation"]["contributions"] and a["summary"] and a["recommendation"]["steps"]
    assert "not confirmed fraud" in a["disclaimer"]


def test_ground_truth_is_never_exposed(client, alert):
    for url in (f"{V}/transactions/{alert['txn_id']}", f"{V}/transactions?limit=5", f"{V}/transactions/{alert['txn_id']}/related"):
        body = client.get(url).text
        assert "is_fraud" not in body and "fraud_type" not in body


def test_related_transactions_really_share_an_entity(client, alert):
    ids = {alert["customer_id"], alert["beneficiary_id"], alert["device_id"]}
    for r in client.get(f"{V}/transactions/{alert['txn_id']}/related").json()["items"]:
        assert r["txn_id"] != alert["txn_id"] and r["links"]
        assert ids & {r["customer_id"], r["beneficiary_id"], r["device_id"]}


@pytest.mark.parametrize("url", ["transactions/T9999999", "transactions/T9999999/related", "accounts/C99999", "nope"])
def test_unknown_resources(client, url):
    assert client.get(f"{V}/{url}").status_code == 404


def test_what_if_scoring_changes_nothing(client):
    before = client.get(f"{V}/overview").json()["total"]
    a, b = (client.post(f"{V}/predictions", json=payload()).json() for _ in range(2))
    assert a["assessment"]["fraud_probability"] == b["assessment"]["fraud_probability"]
    # The fixture model sees few takeovers, so compare with a typical score. test_full_build.py checks alerts.
    typical = client.get(f"{V}/transactions", params={"limit": 1, "offset": before // 2, "sort": "probability"}).json()["items"][0]
    assert a["assessment"]["fraud_probability"] > 10 * typical["probability"]
    assert client.get(f"{V}/overview").json()["total"] == before


def test_ordinary_payment_is_not_flagged(client):
    """Repeat a real low-risk payment with the same payee, device and city."""
    query = {"risk": "LOW", "channel": "UPI", "sort": "probability", "order": "asc", "limit": 1}
    t = client.get(f"{V}/transactions", params=query).json()["items"][0]
    keep = ("customer_id", "channel", "txn_type", "amount", "beneficiary_id", "beneficiary_type", "device_id", "city", "account_balance")
    r = client.post(f"{V}/predictions", json={"transaction": {k: t[k] for k in keep}}).json()
    assert r["assessment"]["risk"] == "LOW" and r["assessment"]["recommendation"]["steps"] == []


def test_committed_scores_persist_update_behaviour_and_survive_restart(client, platform):
    first = client.post(f"{V}/predictions", json=payload("C00002", commit=True)).json()
    txn = first["transaction"]
    stored = client.get(f"{V}/transactions/{txn['txn_id']}").json()
    assert stored["transaction"]["source"] == "api"
    assert stored["assessment"]["fraud_probability"] == pytest.approx(first["assessment"]["fraud_probability"])
    again = client.post(f"{V}/predictions", json=payload("C00002")).json()
    with TestClient(create_app(platform[0])) as restarted:
        replayed = restarted.post(f"{V}/predictions", json=payload("C00002")).json()
    assert replayed["assessment"]["fraud_probability"] == again["assessment"]["fraud_probability"]
    assert again["assessment"]["fraud_probability"] != first["assessment"]["fraud_probability"]  # payee and device now known


def test_unknown_customer_can_be_scored(client):
    r = client.post(f"{V}/predictions", json=payload("NEW-1"))
    assert r.status_code == 200 and 0 <= r.json()["assessment"]["fraud_probability"] <= 1


@pytest.mark.parametrize("change", [
    {"amount": 0}, {"amount": -1}, {"amount": 1e9}, {"channel": "CASH"}, {"txn_type": "POS"}, {"beneficiary_id": "C00001"},
    {"beneficiary_id": "a b;"}, {"failed_logins_24h": -1}, {"surprise": 1}, {"amount": "NaN"}, {"amount": None},
])
def test_invalid_transactions_are_rejected(client, change):
    assert client.post(f"{V}/predictions", json=payload(**change)).status_code == 422


@pytest.mark.parametrize("ts", ["2020-01-01T00:00:00", "2099-01-01T00:00:00"])
def test_out_of_order_transactions_conflict(client, ts):
    assert client.post(f"{V}/predictions", json=payload(timestamp=ts)).status_code == 409


def test_batch_limits(client):
    one = payload()["transaction"]
    assert len(client.post(f"{V}/predictions/batch", json={"transactions": [one] * 3}).json()["items"]) == 3
    assert client.post(f"{V}/predictions/batch", json={"transactions": []}).status_code == 422
    assert client.post(f"{V}/predictions/batch", json={"transactions": [one] * 201}).status_code == 422


def test_review_workflow_keeps_history(client, alert):
    url = f"{V}/transactions/{alert['txn_id']}"
    assert client.get(url).json()["transaction"]["review_status"] == "UNREVIEWED"
    for s in ("IN_REVIEW", "CONFIRMED_FRAUD"):
        assert client.post(f"{url}/reviews", json={"status": s, "note": "called customer"}).status_code == 201
    d = client.get(url).json()
    assert d["transaction"]["review_status"] == "CONFIRMED_FRAUD" and len(d["reviews"]) == 2
    assert client.get(f"{V}/transactions", params={"status": "CONFIRMED_FRAUD"}).json()["total"] == 1
    assert client.post(f"{url}/reviews", json={"status": "MAYBE"}).status_code == 422
    assert client.post(f"{V}/transactions/T9999999/reviews", json={"status": "IN_REVIEW"}).status_code == 404


def test_models_endpoint(client):
    r = client.get(f"{V}/models").json()["platform_synthetic"]
    assert r["feature_importance"] and r["models"]["lightgbm"]["curves"]["pr"]
