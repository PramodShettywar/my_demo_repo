"""Simulator, cleaning and public-dataset loaders."""

import numpy as np
import pandas as pd
import pytest

from fraudshield.data.public import PAYSIM_COLUMNS, download_ulb, load_paysim, load_ulb, ulb_path
from fraudshield.data.schema import FRAUD_TYPES
from fraudshield.data.simulator import SimConfig, simulate
from fraudshield.data.validation import DataValidationError, clean


def test_simulation_is_reproducible_and_seed_sensitive():
    cfg = SimConfig(60, 10, seed=3)
    pd.testing.assert_frame_equal(simulate(cfg), simulate(cfg))
    assert not simulate(cfg).equals(simulate(SimConfig(60, 10, seed=4)))


def test_simulation_is_imbalanced_and_covers_every_fraud_type(cleaned):
    assert 0.001 < cleaned["is_fraud"].mean() < 0.03
    assert set(cleaned.loc[cleaned["is_fraud"] == 1, "fraud_type"]) <= set(FRAUD_TYPES)
    full = simulate(SimConfig(1000, 30, seed=1), dirty=False)
    assert set(full["fraud_type"]) == {*FRAUD_TYPES, "none"}


def test_external_payees_are_not_a_fraud_giveaway(cleaned):
    """Regression: once, only fraud ever paid accounts at other banks."""
    external = cleaned["beneficiary_id"].str.startswith("X")
    assert cleaned.loc[external, "is_fraud"].mean() < 0.2


def test_cleaning_removes_defects_and_accounts_for_every_row(raw):
    df, rejected, rep = clean(raw)
    assert rep.rows_in == rep.rows_out + rep.duplicates_removed + len(rejected)
    assert rep.duplicates_removed > 0 and {"bad_amount", "bad_timestamp"} <= set(rep.quarantined)
    assert df["txn_id"].is_unique and df["timestamp"].is_monotonic_increasing and (df["amount"] > 0).all()
    assert not df[["device_id", "city", "customer_id"]].isna().any().any()
    assert df["account_balance"].isna().any()  # missing balances are flagged later, not invented


@pytest.mark.parametrize(("column", "value", "reason"), [
    ("amount", -5, "bad_amount"), ("amount", 0, "bad_amount"), ("amount", "abc", "bad_amount"), ("amount", 1e12, "bad_amount"),
    ("timestamp", "31/31/2026", "bad_timestamp"), ("channel", "CHEQUE", "unknown_channel"),
    ("customer_id", None, "missing_party"), ("beneficiary_type", "ALIEN", "unknown_beneficiary_type"),
])
def test_bad_rows_are_quarantined_with_a_reason(raw, column, value, reason):
    df = clean(raw)[0].head(100).copy()
    df[column] = df[column].astype(object)
    df.loc[5, column] = value
    kept, rejected, _ = clean(df)
    assert len(kept) == 99 and rejected["reason"].tolist() == [reason]


def test_unusable_feeds_are_refused(raw):
    with pytest.raises(DataValidationError, match="missing required columns"):
        clean(raw.drop(columns="amount"))
    broken = clean(raw)[0].head(100).assign(amount=-1)
    with pytest.raises(DataValidationError, match="rows rejected"):
        clean(broken)


def _paysim(n=4000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "step": np.sort(rng.integers(1, 200, n)), "type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"], n),
        "amount": rng.lognormal(8, 1, n), "nameOrig": [f"C{i}" for i in range(n)], "oldbalanceOrg": rng.lognormal(9, 1, n),
        "newbalanceOrig": 0.0, "nameDest": rng.choice([f"C9{i}" for i in range(50)], n), "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0, "isFraud": (rng.random(n) < .02).astype(int), "isFlaggedFraud": 0})[PAYSIM_COLUMNS]


def test_paysim_loader_drops_leaky_columns_and_uses_only_the_past(tmp_path):
    df = _paysim()
    df.to_csv(tmp_path / "p.csv", index=False)
    ds, _ = load_paysim(tmp_path / "p.csv")
    assert not {"newbalanceOrig", "newbalanceDest", "isFlaggedFraud", "isFraud"} & set(ds.X.columns)
    assert not any("payer_balance" in c or "to_balance" in c for c in ds.X.columns)  # scripted artefact
    i = 3000
    past = df[(df["nameDest"] == df["nameDest"][i]) & (df["step"] < df["step"][i])]
    assert ds.X["payee_prior_count"].iloc[i] == len(past)
    assert np.expm1(ds.X["log_payee_prior_amount"].iloc[i]) == pytest.approx(past["amount"].sum(), rel=1e-3)


def test_ulb_checksum_mismatch_is_detected(tmp_path):
    p = ulb_path(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        download_ulb(tmp_path)


def test_ulb_duplicates_are_removed_before_splitting(tmp_path):
    n = 1000
    df = pd.DataFrame({"Time": np.arange(n), **{f"V{i}": np.random.default_rng(i).normal(size=n) for i in range(1, 29)},
                       "Amount": 10.0, "Class": (np.arange(n) % 50 == 0).astype(int)})
    pd.concat([df, df.tail(30)]).to_csv(tmp_path / "u.csv", index=False)
    ds, info = load_ulb(tmp_path / "u.csv")
    assert info["duplicates_removed"] == 30 and len(ds.X) == n
