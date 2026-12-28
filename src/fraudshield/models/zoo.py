"""Candidate models. Every scorer exposes `score(X)`: higher means more suspicious."""

import os

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

# Threads per training process. Set FRAUDSHIELD_JOBS when running pipelines side by side: two
# OpenMP pools competing for the same cores are many times slower than either alone.
JOBS = int(os.environ.get("FRAUDSHIELD_JOBS", os.cpu_count() or 1))

SUPERVISED = ("logistic_regression", "random_forest", "xgboost", "lightgbm")
ANOMALY = ("isolation_forest", "autoencoder")
LABELS = {
    "logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
    "xgboost": "XGBoost", "lightgbm": "LightGBM",
    "isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder",
}
STRATEGIES = ("none", "class_weight", "undersample", "smote")


def rebalance(X, y, strategy: str, seed: int):
    """Apply an imbalance strategy to TRAINING rows only. Returns X, y, positive-class weight."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if strategy == "class_weight":
        # Square root of the ratio: the full ratio over-corrects at sub-1% prevalence.
        return X, y, float(np.sqrt(len(neg) / len(pos)))
    if strategy == "undersample":
        idx = np.sort(np.r_[pos, rng.choice(neg, min(len(neg), 30 * len(pos)), replace=False)])
        return X[idx], y[idx], 1.0
    if strategy == "smote":
        if len(pos) / len(neg) < 0.05 and len(pos) > 5:
            X, y = SMOTE(sampling_strategy=0.05, random_state=seed).fit_resample(X, y)
        return X, y, 1.0
    return X, y, 1.0


class ProbaScorer:
    """Wraps a scikit-learn style classifier."""

    def __init__(self, model):
        self.model = model

    def score(self, X) -> np.ndarray:
        """Uncalibrated positive-class score."""
        return self.model.predict_proba(X)[:, 1]


class IsolationForestScorer:
    """Unsupervised: isolates points that are easy to separate from the rest."""

    def __init__(self, model):
        self.model = model

    def score(self, X) -> np.ndarray:
        """Negated so that higher means more anomalous."""
        return -self.model.score_samples(X)


class AutoencoderScorer:
    """Learns to reconstruct legitimate behaviour; fraud reconstructs badly."""

    def __init__(self, seed: int, max_rows: int = 60_000):
        self.prep = make_pipeline(
            QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=seed),
            StandardScaler(),
        )
        self.net = MLPRegressor(hidden_layer_sizes=(32, 10, 32), early_stopping=True, max_iter=150, batch_size=512,
                                random_state=seed, n_iter_no_change=4)
        self.seed, self.max_rows = seed, max_rows

    def fit(self, X_legit) -> "AutoencoderScorer":
        """Fit on legitimate rows only."""
        rng = np.random.default_rng(self.seed)
        X_legit = X_legit[rng.choice(len(X_legit), min(len(X_legit), self.max_rows), replace=False)]
        Z = self.prep.fit_transform(X_legit)
        self.net.fit(Z, Z)
        return self

    def score(self, X) -> np.ndarray:
        """Mean squared reconstruction error."""
        Z = self.prep.transform(X)
        return np.mean((self.net.predict(Z) - Z) ** 2, axis=1)


def fit_model(name: str, X, y, X_val, y_val, *, strategy: str = "class_weight", seed: int = 42):
    """Train one candidate. Validation data is used only for early stopping of the boosters."""
    if name == "logistic_regression":
        model = make_pipeline(
            QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=seed),
            LogisticRegression(class_weight="balanced", max_iter=600, alpha=2.0),
        )
        return ProbaScorer(model.fit(X, y))
    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=5, max_features="sqrt", max_samples=0.5,
            class_weight="balanced_subsample", n_jobs=JOBS, random_state=seed)
        return ProbaScorer(model.fit(X, y))
    if name == "isolation_forest":
        model = IsolationForest(n_estimators=200, max_samples=4096, n_jobs=JOBS, random_state=seed)
        return IsolationForestScorer(model.fit(X))
    if name == "autoencoder":
        return AutoencoderScorer(seed).fit(X[y == 0])

    Xb, yb, weight = rebalance(X, y, strategy, seed)
    if name == "xgboost":
        model = xgb.XGBClassifier(
            n_estimators=900, learning_rate=0.05, max_depth=6, min_child_weight=5, subsample=0.8,
            colsample_bytree=0.6, reg_lambda=5, scale_pos_weight=weight, tree_method="hist",
            eval_metric="aucpr", early_stopping_rounds=60, n_jobs=JOBS, random_state=seed)
        return ProbaScorer(model.fit(Xb, yb, eval_set=[(X_val, y_val)], verbose=False))
    if name == "lightgbm":
        model = lgb.LGBMClassifier(
            n_estimators=900, learning_rate=0.03, num_leaves=31, min_child_samples=60, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, scale_pos_weight=weight,
            n_jobs=JOBS, random_state=seed, deterministic=True, force_col_wise=True, verbose=-1)
        return ProbaScorer(model.fit(
            Xb, yb, eval_X=X_val, eval_y=y_val, eval_metric="average_precision",
            callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)]))
    raise ValueError(f"unknown model: {name}")
