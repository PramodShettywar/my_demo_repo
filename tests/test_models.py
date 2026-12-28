"""Metrics, splitting, leakage guards, model quality and explanations."""

import joblib
import numpy as np
import pandas as pd
import pytest

from fraudshield.explain.explainer import Explainer
from fraudshield.explain.patterns import match_patterns, recommend
from fraudshield.features.engine import FEATURE_NAMES
from fraudshield.models.champion import ChampionModel, PlattCalibrator
from fraudshield.models.metrics import choose_threshold, evaluate
from fraudshield.models.train import Dataset, assert_no_leakage, chronological_split
from fraudshield.models.zoo import STRATEGIES, fit_model, rebalance


def test_metrics_match_hand_calculation():
    m = evaluate([0, 0, 0, 0, 1, 1], [.1, .2, .3, .9, .8, .4], .5, amount=[1, 1, 1, 1, 30, 10])
    assert m["confusion"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 1}
    assert (m["precision"], m["recall"], m["f1"], m["false_positive_rate"]) == (.5, .5, .5, .25)
    assert m["fraud_value_detection_rate"] == .75


def test_threshold_respects_false_positive_cap():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < .01).astype(int)
    s = rng.normal(size=len(y)) + 2 * y
    for cap in (.001, .005, .02):
        assert ((s >= choose_threshold(y, s, cap)) & (y == 0)).sum() / (y == 0).sum() <= cap


def test_threshold_handles_ties_and_impossible_caps():
    y, s = np.array([1, 0, 0, 1]), np.array([.5, .5, .5, .5])
    assert (s >= choose_threshold(y, s, .1)).sum() == 0  # one tied block: cannot satisfy the cap, so no alerts
    assert choose_threshold(y, s, 1.0) == .5


def test_split_is_chronological_even_with_ties():
    order = np.repeat(np.arange(100), 10)
    split = chronological_split(order, warmup=5)
    assert (split[order < 5] == "drop").all()
    assert all(len(set(split[order == t])) == 1 for t in range(100))
    with pytest.raises(ValueError, match="sorted"):
        chronological_split(order[::-1])


def test_leakage_guard_rejects_overlap_and_label_columns():
    order = np.arange(100.0)
    y = (order % 10 == 0).astype(int)
    good = Dataset("d", pd.DataFrame({"a": order}), y, order, order, chronological_split(order))
    assert assert_no_leakage(good)["chronological"]
    mixed = good.split.copy()
    mixed[-1] = "train"
    with pytest.raises(AssertionError, match="overlaps"):
        assert_no_leakage(Dataset("d", good.X, y, order, order, mixed))
    with pytest.raises(AssertionError, match="label-like"):
        assert_no_leakage(Dataset("d", good.X.assign(isFlaggedFraud=0), y, order, order, good.split))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_rebalancing_never_loses_fraud(strategy):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(5000, 4)), (np.arange(5000) % 200 == 0).astype(int)
    X2, y2, w = rebalance(X, y, strategy, 0)
    assert len(X2) == len(y2) and y2.sum() >= y.sum() and w >= 1


def test_training_is_reproducible():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=3000) > 2.5).astype(int)
    a, b = (fit_model("lightgbm", X[:2000], y[:2000], X[2000:], y[2000:], seed=1).score(X) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_calibration_preserves_ranking():
    rng = np.random.default_rng(0)
    raw = rng.random(500)
    p = PlattCalibrator().fit(raw, (rng.random(500) < raw).astype(int)).transform(raw)
    assert (np.argsort(p, kind="stable") == np.argsort(raw, kind="stable")).all()


# ------------------------------------------------------------------ built platform
def test_platform_quality_and_leakage_report(platform):
    r = platform[1]
    base = r["splits"]["test"]["fraud_rate"]
    best = r["models"][r["champion"]]["test"]
    assert best["pr_auc"] > 30 * base  # far better than chance
    assert best["pr_auc"] < 0.995  # near-perfect scores would mean leakage
    assert r["champion_test"]["false_positive_rate"] < .015
    assert r["checks"]["pr_auc_shuffled_labels"] < 8 * base  # nothing learnt from random labels
    assert set(r["models"]) == {"logistic_regression", "random_forest", "xgboost", "lightgbm", "isolation_forest", "autoencoder"}


def test_shap_values_add_up_to_the_model_output(platform):
    cfg = platform[0]
    model = ChampionModel.load(cfg.artifacts_dir / "champion.joblib")
    bg = joblib.load(cfg.artifacts_dir / "engine.joblib")["background"]
    v, base = Explainer(model, bg).shap_values(bg[:40])
    p = model.scorer.score(bg[:40])
    total = base + v.sum(axis=1)
    margin = p if model.name == "random_forest" else np.log(p / (1 - p))
    np.testing.assert_allclose(total, margin, atol=1e-3)


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "xgboost", "lightgbm"])
def test_explainer_supports_every_possible_champion(name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, len(FEATURE_NAMES))).astype(np.float32)
    y = (X[:, 0] + .3 * rng.normal(size=1500) > 1.2).astype(int)
    m = fit_model(name, X[:1000], y[:1000], X[1000:], y[1000:])
    champ = ChampionModel(name, m, PlattCalibrator().fit(m.score(X), y), .5, FEATURE_NAMES, "t")
    e = Explainer(champ, X[:100]).explain(X[int(np.argmax(X[:, 0]))])
    assert e["contributions"][0]["feature"] == FEATURE_NAMES[0] and e["contributions"][0]["shap_value"] > 0


def test_risk_bands_have_no_gaps():
    m = ChampionModel("x", None, None, .2, [], "v")
    assert [m.risk_band(p) for p in (0, .1999, .2, .5, .9, 1)] == ["LOW", "LOW", "MEDIUM", "HIGH", "CRITICAL", "CRITICAL"]


def test_patterns_report_evidence_and_low_risk_needs_no_action():
    f = dict.fromkeys(FEATURE_NAMES, 0.0) | {"is_p2p": 1, "customer_txn_count": 40, "is_new_device": 1, "failed_logins_24h": 4,
                                            "hours_since_reset": 1, "amount_to_balance": .8}
    top = match_patterns(f)[0]
    assert top["pattern"] == "account_takeover" and len(top["evidence"]) == 4
    assert recommend("HIGH", [top])["steps"] and recommend("LOW", [])["steps"] == []
    assert match_patterns(dict.fromkeys(FEATURE_NAMES, 0.0) | {"hours_since_reset": 720}) == []
