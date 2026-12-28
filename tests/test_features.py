"""The feature engine: correctness, causality and training/serving parity."""

import numpy as np
import pandas as pd
import pytest

from fraudshield.features.engine import CAP_HOURS, FEATURE_NAMES, FEATURES, FeatureEngine


def txn(minute=0.0, **kw):
    """A plain UPI transfer `minute` minutes after a fixed start."""
    return {"timestamp": 1_785_000_000 + minute * 60, "customer_id": "C1", "channel": "UPI", "txn_type": "P2P", "amount": 1000.0,
            "beneficiary_id": "C2", "beneficiary_type": "ACCOUNT", "device_id": "D1", "city": "Mumbai", "account_balance": 5000.0,
            "failed_logins_24h": 0, "hours_since_credential_reset": None, "account_age_days": 100, **kw}


def play(*txns):
    """Feed transactions in order."""
    e = FeatureEngine()
    for t in txns:
        e.update(t)
    return e


def test_every_feature_is_documented_and_finite(cleaned):
    X = FeatureEngine().transform(cleaned.head(3000))
    assert list(X.columns) == FEATURE_NAMES == list(FEATURES)
    assert np.isfinite(X.to_numpy()).all()


def test_first_ever_transaction_has_no_history():
    f = FeatureEngine().compute(txn())
    assert f["txn_count_24h"] == f["customer_txn_count"] == f["is_new_device"] == 0
    assert f["is_new_payee"] == 1 and f["hours_since_reset"] == CAP_HOURS


def test_velocity_windows():
    e = play(txn(0, amount=50), txn(30, amount=50), txn(55, amount=500))
    f = e.compute(txn(60))
    assert (f["txn_count_10m"], f["txn_count_1h"], f["small_txn_count_1h"], f["amount_sum_1h"]) == (1, 3, 2, 600)
    f = e.compute(txn(60 * 24 + 40))
    assert (f["txn_count_1h"], f["txn_count_24h"]) == (0, 1)


def test_new_device_and_payee():
    f = play(txn(0)).compute(txn(10, device_id="D9", beneficiary_id="C3"))
    assert f["is_new_device"] == f["is_new_payee"] == 1
    f = play(txn(0)).compute(txn(120))
    assert f["is_new_device"] == f["is_new_payee"] == 0 and f["device_age_hours"] == pytest.approx(2)


def test_impossible_travel():
    f = play(txn(0)).compute(txn(30, city="London"))
    assert f["distance_km"] == pytest.approx(7190, rel=.02) and f["implied_speed_kmh"] > 5000 - 1
    assert play(txn(0)).compute(txn(30, city="UNKNOWN"))["distance_km"] == 0


def test_mule_flow():
    e = play(*[txn(i, customer_id=f"C{10 + i}", beneficiary_id="C1", amount=5000) for i in range(3)])
    out = e.compute(txn(20, amount=14_000))
    assert out["payer_in_count_24h"] == 3 and out["payer_pass_through"] == pytest.approx(14 / 15)
    assert out["payer_mins_since_inflow"] == 18
    into = e.compute(txn(21, customer_id="C50", beneficiary_id="C1"))
    assert into["payee_senders_24h"] == 3 and into["payee_new_sender_ratio_7d"] == 1


def test_missing_and_zero_balance():
    assert FeatureEngine().compute(txn(account_balance=float("nan")))["balance_missing"] == 1
    assert FeatureEngine().compute(txn(account_balance=0.0))["amount_to_balance"] == 5  # capped, not infinite


def test_features_never_depend_on_the_future(cleaned):
    """Changing everything after row k must not alter features up to row k."""
    df, k = cleaned.head(4000), 2500
    altered = df.copy()
    altered.loc[altered.index[k:], "amount"] *= 50
    altered.loc[altered.index[k:], "device_id"] = "D_EVIL"
    a, b = FeatureEngine().transform(df), FeatureEngine().transform(altered)
    pd.testing.assert_frame_equal(a.iloc[:k], b.iloc[:k])
    assert not a.iloc[k:].equals(b.iloc[k:])


def test_features_ignore_labels(cleaned):
    df = cleaned.head(2000)
    flipped = df.assign(is_fraud=1 - df["is_fraud"], fraud_type="x")
    pd.testing.assert_frame_equal(FeatureEngine().transform(df), FeatureEngine().transform(flipped))


def test_batch_and_online_features_are_identical(cleaned):
    df = cleaned.head(3000)
    batch = FeatureEngine().transform(df)
    e = FeatureEngine()
    e.transform(df.iloc[:2900])
    for i in range(2900, 3000):
        row = df.iloc[i].to_dict()
        row["timestamp"] = row["timestamp"].isoformat()  # what the API passes in
        np.testing.assert_array_equal(np.array(list(e.compute(row).values()), np.float32), batch.iloc[i].to_numpy())
        e.update(row)


def test_compute_is_read_only():
    e = play(txn(0))
    assert e.compute(txn(5, device_id="D7")) == e.compute(txn(5, device_id="D7"))
    assert "C99" not in e.customers and e.compute(txn(5, customer_id="C99")) and "C99" not in e.customers


def test_out_of_order_batches_are_refused(cleaned):
    with pytest.raises(ValueError, match="time-ordered"):
        FeatureEngine().transform(cleaned.head(50).iloc[::-1])
