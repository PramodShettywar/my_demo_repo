"""The deployable model: a scorer, a probability calibrator and an alert threshold."""

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Maps raw scores to probabilities; monotone, so rankings (and PR-AUC) are unchanged."""

    def fit(self, raw, y) -> "PlattCalibrator":
        """Fit on data the model never trained on."""
        self.lr = LogisticRegression(alpha=1e-6).fit(_logit(raw).reshape(-1, 1), y)
        return self

    def transform(self, raw) -> np.ndarray:
        """Calibrated probability."""
        return self.lr.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]


@dataclass
class ChampionModel:
    """Everything needed to score a feature matrix in production."""

    name: str
    scorer: object
    calibrator: PlattCalibrator
    threshold: float
    feature_names: list[str]
    version: str
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, X) -> np.ndarray:
        """Calibrated fraud probability per row."""
        return self.calibrator.transform(self.scorer.score(np.asarray(X, dtype=np.float32)))

    def risk_band(self, p: float) -> str:
        """LOW is below the alert threshold; everything else is an alert."""
        if p < self.threshold:
            return "LOW"
        return "CRITICAL" if p >= 0.9 else "HIGH" if p >= 0.5 else "MEDIUM"

    def save(self, path: Path) -> None:
        """Persist to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> "ChampionModel":
        """Load a trusted local artefact (joblib files can execute code: never load untrusted ones)."""
        return joblib.load(path)
