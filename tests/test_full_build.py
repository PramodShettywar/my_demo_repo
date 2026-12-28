"""Scenario checks on the real trained model. Skipped until `python -m fraudshield.cli build` has run."""

import pytest

from fraudshield.config import get_settings
from fraudshield.service import ArtifactsMissing, FraudService

UPI = {"channel": "UPI", "txn_type": "P2P", "beneficiary_type": "ACCOUNT", "merchant_category": "none", "account_balance": 50_000,
       "failed_logins_24h": 0, "hours_since_credential_reset": None, "city": "UNKNOWN", "device_id": "UNKNOWN"}
CUSTOMERS = [f"C{i:05d}" for i in range(0, 5000, 100)]


@pytest.fixture(scope="module")
def svc():
    try:
        return FraudService(get_settings())
    except ArtifactsMissing as e:
        pytest.skip(str(e))


def flagged(svc, **kw):
    """Share of 50 customers for whom the scenario raises an alert (nothing is stored)."""
    return sum(svc.score({**UPI, **kw, "customer_id": c}, False)["assessment"]["is_alert"] for c in CUSTOMERS) / len(CUSTOMERS)


def test_account_takeover_is_flagged(svc):
    assert flagged(svc, amount=45_000, beneficiary_id="X99999", device_id="D999999", failed_logins_24h=5,
                   hours_since_credential_reset=.4) > .9


def test_everyday_merchant_payment_is_not_flagged(svc):
    assert flagged(svc, amount=350, beneficiary_id="M00001", beneficiary_type="MERCHANT", txn_type="P2M",
                   merchant_category="grocery") < .05


def test_one_innocent_oddity_is_not_enough(svc):
    """A first payment of a normal amount to a new payee should pass."""
    assert flagged(svc, amount=800, beneficiary_id="X88888") < .1


def test_stored_scores_match_rescoring(svc):
    rows, _ = svc.store.search(limit=50)
    for r in rows:
        x = svc.store.features(r["txn_id"]).reshape(1, -1)
        assert svc.model.predict_proba(x)[0] == pytest.approx(r["probability"], abs=1e-6)
