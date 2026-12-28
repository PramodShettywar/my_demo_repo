"""End-to-end pipelines: simulate -> clean -> features -> train -> score -> store, plus benchmarks."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import Settings
from .data.public import download_paysim, download_ulb, load_paysim, load_ulb
from .data.simulator import SimConfig, simulate
from .data.validation import clean
from .explain.explainer import Explainer
from .explain.patterns import match_patterns
from .features.engine import FEATURE_NAMES, FEATURES, FeatureEngine
from .models.train import Dataset, chronological_split, run_experiment
from .storage.db import Store, iso, pack


def write_json(path: Path, obj) -> None:
    """Write compact JSON; docs/EVALUATION_REPORT.md is the readable version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, default=float) + "\n")


def build_platform(cfg: Settings, log=print) -> dict:
    """Train the platform model on simulated data and build the operational store."""
    t0 = time.perf_counter()
    raw = simulate(SimConfig(cfg.n_customers, cfg.n_days, cfg.seed))
    df, rejected, quality = clean(raw)
    cfg.data_dir.joinpath("processed").mkdir(parents=True, exist_ok=True)
    rejected.to_csv(cfg.data_dir / "processed" / "quarantine.csv", index=False)
    log(f"[platform] {len(raw):,} raw -> {len(df):,} clean ({time.perf_counter() - t0:.0f}s)")

    engine = FeatureEngine()
    X = engine.transform(df)
    log(f"[platform] {X.shape[1]} features ({time.perf_counter() - t0:.0f}s)")

    order = df["timestamp"].to_numpy(dtype="datetime64[us]").astype("int64") / 1e6
    ds = Dataset("platform_synthetic", X, df["is_fraud"].to_numpy(), order, df["amount"].to_numpy(),
                 chronological_split(order, warmup=order[0] + cfg.warmup_days * 86_400),
                 fraud_type=df["fraud_type"].to_numpy())
    champion, report, proba = run_experiment(ds, seed=cfg.seed, max_fpr=cfg.max_alert_fpr, log=log)

    # Score only the held-out window: the dashboard never shows rows the model learnt from.
    test = ds.part("test")
    risk = np.array([champion.risk_band(p) for p in proba[test]])
    F = X.to_numpy(np.float32)
    df["timestamp"] = df["timestamp"].map(iso)
    out = df.drop(columns=["is_fraud", "fraud_type"])  # ground truth stays out of the store
    out["source"] = "batch"
    for col in ("probability", "risk", "pattern", "model_version", "features"):
        out[col] = None
    alert_pattern = []
    for i, r in zip(test, risk, strict=True):
        found = match_patterns(dict(zip(FEATURE_NAMES, F[i].tolist(), strict=True))) if r != "LOW" else []
        alert_pattern.append(found[0]["pattern"] if found else ("unusual_behaviour" if r != "LOW" else None))
    scored = pd.DataFrame({"probability": proba[test], "risk": risk, "pattern": alert_pattern,
                           "model_version": champion.version, "features": [pack(F[i]) for i in test]}, index=test)
    out.loc[test, scored.columns] = scored.astype(object)

    # How often the rule-based pattern label agrees with the simulator's true fraud type.
    truth = ds.fraud_type[test]
    caught = (truth != "none") & (risk != "LOW")
    report["pattern_agreement_on_caught_fraud"] = float((np.array(alert_pattern, dtype=object)[caught] == truth[caught]).mean())

    # Global feature importance from SHAP on a test sample
    rng = np.random.default_rng(cfg.seed)
    background = F[rng.choice(ds.part("train"), 500, replace=False)]
    sample = np.unique(np.r_[test[risk != "LOW"], rng.choice(test, 2000, replace=False)])
    sv, _ = Explainer(champion, background).shap_values(F[sample])
    imp = np.abs(sv).mean(axis=0)
    report["feature_importance"] = [{"feature": FEATURE_NAMES[i], "label": FEATURES[FEATURE_NAMES[i]],
                                     "mean_abs_shap": float(imp[i])} for i in np.argsort(-imp)]
    report["data_quality"] = quality.to_dict()
    report["test_window"] = {"start": out["timestamp"].iloc[test[0]], "end": out["timestamp"].iloc[-1],
                             "days": float((order[-1] - order[test[0]]) / 86_400)}
    report["alerts_per_day"] = float((risk != "LOW").sum() / report["test_window"]["days"])

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    champion.save(cfg.artifacts_dir / "champion.joblib")
    joblib.dump({"engine": engine, "background": background}, cfg.artifacts_dir / "engine.joblib", compress=3)
    Store(cfg.db_path).create(out, {"model_version": champion.version, "threshold": champion.threshold,
                                    "test_window": report["test_window"]})
    write_json(cfg.reports_dir / "metrics_platform_synthetic.json", report)
    log(f"[platform] done in {time.perf_counter() - t0:.0f}s")
    return report


def benchmark(cfg: Settings, name: str, log=print) -> dict:
    """Run the same protocol on a public dataset."""
    download, load = {"ulb": (download_ulb, load_ulb), "paysim": (download_paysim, load_paysim)}[name]
    ds, info = load(download(cfg.data_dir))
    _, report, _ = run_experiment(ds, seed=cfg.seed, max_fpr=cfg.max_alert_fpr, log=log)
    report["source"] = info
    write_json(cfg.reports_dir / f"metrics_{ds.name}.json", report)
    return report
