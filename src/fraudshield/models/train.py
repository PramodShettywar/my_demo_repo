"""Training protocol, identical for every dataset.

    train -> fit candidates
    valid_a -> early stopping, imbalance-strategy choice, champion choice
    valid_b -> probability calibration and alert thresholds
    test -> reported once, never used for any decision

All splits are chronological: the future is always predicted from the past.
"""

import hashlib
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .champion import ChampionModel, PlattCalibrator
from .metrics import bootstrap_pr_auc, choose_threshold, curves, evaluate
from .zoo import ANOMALY, LABELS, STRATEGIES, SUPERVISED, fit_model


@dataclass
class Dataset:
    """Model-ready data in chronological order."""

    name: str
    X: pd.DataFrame
    y: np.ndarray
    order: np.ndarray  # monotone time key
    amount: np.ndarray
    split: np.ndarray  # "train" | "valid_a" | "valid_b" | "test" | "drop"
    fraud_type: np.ndarray | None = None
    train_negative_cap: int | None = None

    def part(self, name: str) -> np.ndarray:
        """Row indices of one split."""
        return np.flatnonzero(self.split == name)


def chronological_split(order: np.ndarray, cuts=(0.6, 0.7, 0.8), warmup: float | None = None) -> np.ndarray:
    """Assign splits by time quantile. Rows with equal timestamps never straddle a boundary."""
    order = np.asarray(order)
    if np.any(np.diff(order) < 0):
        raise ValueError("rows must be sorted by time")
    edges = [order[int(c * len(order))] for c in cuts]
    out = np.select([order < edges[0], order < edges[1], order < edges[2]],
                    ["train", "valid_a", "valid_b"], "test").astype(object)
    if warmup is not None:
        out[order < warmup] = "drop"
    return out


def assert_no_leakage(ds: Dataset) -> dict:
    """Fail loudly if splits overlap in time or a label-like column became a feature."""
    names = ("train", "valid_a", "valid_b", "test")
    bounds = {n: (ds.order[ds.part(n)].min(), ds.order[ds.part(n)].max()) for n in names}
    for a, b in zip(names, names[1:], strict=False):
        if not bounds[a][1] < bounds[b][0]:
            raise AssertionError(f"{a} overlaps {b} in time")
    banned = {"is_fraud", "fraud_type", "class", "isfraud", "isflaggedfraud", "newbalanceorig", "newbalancedest"}
    leaked = banned & {c.lower() for c in ds.X.columns}
    if leaked:
        raise AssertionError(f"label-like features: {leaked}")
    return {"chronological": True, "label_columns_in_features": False}


def shuffled_label_check(ds: Dataset, seed: int) -> dict:
    """With labels shuffled, a leak-free pipeline must score near the base rate.

    Validation labels are shuffled too: early stopping on real ones would itself pass on signal.
    Averaged over five shuffles, because any single random model can be lucky.
    """
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    tr, va, te = ds.part("train"), ds.part("valid_a"), ds.part("test")
    pos = tr[ds.y[tr] == 1]
    neg = rng.choice(tr[ds.y[tr] == 0], min(40 * len(pos), int((ds.y[tr] == 0).sum())), replace=False)
    idx = np.sort(np.r_[pos, neg])
    X = ds.X.to_numpy(np.float32)
    scores = []
    for i in range(5):
        m = fit_model("lightgbm", X[idx], rng.permutation(ds.y[idx]), X[va], rng.permutation(ds.y[va]), strategy="none", seed=seed + i)
        scores.append(average_precision_score(ds.y[te], m.score(X[te])))
    return {"pr_auc_shuffled_labels": float(np.mean(scores)), "pr_auc_shuffled_labels_runs": [float(s) for s in scores],
            "test_base_rate": float(ds.y[te].mean())}


def run_experiment(ds: Dataset, *, seed: int = 42, max_fpr: float = 0.005, log=print) -> tuple[ChampionModel, dict, np.ndarray]:
    """Train every candidate. Returns (champion, report, champion probabilities for every row)."""
    checks = assert_no_leakage(ds)
    X, y = ds.X.to_numpy(np.float32), ds.y.astype(int)
    tr, va, vb, te = (ds.part(n) for n in ("train", "valid_a", "valid_b", "test"))
    if ds.train_negative_cap:  # thin *training* negatives only; validation and test stay intact
        rng = np.random.default_rng(seed)
        neg = tr[y[tr] == 0]
        if len(neg) > ds.train_negative_cap:
            tr = np.sort(np.r_[tr[y[tr] == 1], rng.choice(neg, ds.train_negative_cap, replace=False)])

    from sklearn.metrics import average_precision_score as ap

    # 1. Imbalance strategy, compared on LightGBM and decided on validation data
    ablation = {}
    for s in STRATEGIES:
        m = fit_model("lightgbm", X[tr], y[tr], X[va], y[va], strategy=s, seed=seed)
        ablation[s] = float(ap(y[va], m.score(X[va])))
    strategy = max(ablation, key=ablation.get)
    log(f"[{ds.name}] imbalance strategy: {strategy} {({k: round(v, 4) for k, v in ablation.items()})}")

    # 2. Candidates
    models, scorers = {}, {}
    for name in (*SUPERVISED, *ANOMALY):
        t0 = time.perf_counter()
        scorer = scorers[name] = fit_model(name, X[tr], y[tr], X[va], y[va], strategy=strategy, seed=seed)
        fit_s = time.perf_counter() - t0
        s_te = scorer.score(X[te])
        thr = choose_threshold(y[vb], scorer.score(X[vb]), max_fpr)
        res = {
            "label": LABELS[name], "kind": "supervised" if name in SUPERVISED else "anomaly",
            "valid_pr_auc": float(ap(y[va], scorer.score(X[va]))),
            "test": evaluate(y[te], s_te, thr, ds.amount[te]),
            "test_pr_auc_ci95": bootstrap_pr_auc(y[te], s_te, n=100, seed=seed),
            "curves": curves(y[te], s_te), "fit_seconds": round(fit_s, 1),
        }
        if ds.fraud_type is not None:
            ft = ds.fraud_type[te]
            res["recall_by_type"] = {str(k): float((s_te[ft == k] >= thr).mean()) for k in np.unique(ft) if k != "none"}
        models[name] = res
        log(f"[{ds.name}] {name:20s} valid PR-AUC {res['valid_pr_auc']:.4f} | test PR-AUC {res['test']['pr_auc']:.4f} "
            f"recall {res['test']['recall']:.3f} precision {res['test']['precision']:.3f} "
            f"FPR {res['test']['false_positive_rate']:.4%} ({fit_s:.0f}s)")

    # 3. Champion: best supervised model on validation, then calibrated
    best = max(SUPERVISED, key=lambda n: models[n]["valid_pr_auc"])
    cal = PlattCalibrator().fit(scorers[best].score(X[vb]), y[vb])
    threshold = choose_threshold(y[vb], cal.transform(scorers[best].score(X[vb])), max_fpr)
    digest = hashlib.sha256(pd.util.hash_pandas_object(ds.X.iloc[tr], index=False).to_numpy().tobytes()).hexdigest()[:8]
    champion = ChampionModel(best, scorers[best], cal, threshold, list(ds.X.columns), f"{best}-{digest}",
                             {"dataset": ds.name, "seed": seed})
    proba = champion.predict_proba(X)
    edges = [0, .02, .1, .3, .5, .7, .9, 1.0001]
    reliability = []
    for lo, hi in zip(edges, edges[1:], strict=False):
        m = (proba[te] >= lo) & (proba[te] < hi)
        if m.any():
            reliability.append({"from": lo, "to": min(hi, 1.0), "n": int(m.sum()),
                                "mean_predicted": float(proba[te][m].mean()), "observed_rate": float(y[te][m].mean())})
    report = {
        "dataset": ds.name, "champion": best, "champion_label": LABELS[best], "version": champion.version,
        "threshold": threshold, "seed": seed, "max_alert_fpr": max_fpr,
        "imbalance_strategy": strategy, "imbalance_ablation_valid_pr_auc": ablation,
        "splits": {n: {"rows": len(ds.part(n)), "frauds": int(y[ds.part(n)].sum()),
                       "fraud_rate": float(y[ds.part(n)].mean())} for n in ("train", "valid_a", "valid_b", "test")},
        "n_features": X.shape[1], "checks": {**checks, **shuffled_label_check(ds, seed)},
        "calibration": reliability, "models": models,
        "champion_test": evaluate(y[te], proba[te], threshold, ds.amount[te]),
    }
    log(f"[{ds.name}] champion: {best}, threshold {threshold:.3f}")
    return champion, report, proba
