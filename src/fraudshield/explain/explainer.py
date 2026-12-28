"""SHAP explanations for the champion model."""

import warnings

import numpy as np
import shap

from ..features.engine import FEATURES
from ..models.champion import ChampionModel


def format_value(name: str, v: float) -> str:
    """Render a feature value the way an analyst would write it."""
    if name.startswith(("is_", "payee_is")) or name == "balance_missing":
        return "yes" if v >= 0.5 else "no"
    if name == "log_amount":
        return f"INR {np.expm1(v):,.0f}"
    if name.startswith("amount_sum") or name == "payer_in_amount_24h":
        return f"INR {v:,.0f}"
    if name in ("amount_to_balance", "hour_rarity", "payee_new_sender_ratio_7d", "payer_pass_through"):
        return f"{v:.0%}"
    if name == "hour_of_day":
        return f"{int(v):02d}:00"
    if name in ("hours_since_reset", "device_age_hours") and v >= 720:
        return "30 days or more"
    if name == "amount_zscore":
        return f"{v:+.1f} standard deviations"
    if name in ("amount_vs_max", "velocity_vs_normal"):
        return f"{v:.1f}x"
    return f"{v:,.0f}" if float(v).is_integer() or abs(v) >= 100 else f"{v:,.1f}"


def format_probability(p: float) -> str:
    """Percentage that never claims certainty."""
    return ">99.9%" if p > 0.999 else "<0.1%" if p < 0.001 else f"{p:.1%}"


class Explainer:
    """Per-transaction feature contributions, in log-odds of the uncalibrated model score."""

    def __init__(self, model: ChampionModel, background: np.ndarray | None = None):
        self.model = model
        inner = model.scorer.model
        if model.name == "logistic_regression":
            # Explain the linear step in its transformed space; columns map one to one.
            self._prep, self._pre = inner[:-1], True
            self._shap = shap.LinearExplainer(inner[-1], self._prep.transform(background))
        else:
            self._pre = False
            self._shap = shap.TreeExplainer(inner)

    def shap_values(self, X) -> tuple[np.ndarray, float]:
        """(rows x features contributions, base value) for the fraud class."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        with warnings.catch_warnings():  # stale notice about LightGBM's output shape; handled below
            warnings.filterwarnings("ignore", message="LightGBM binary classifier")
            values = self._raw(X)
        base = np.ravel(self._shap.expected_value)
        if values.ndim == 3:  # random forest: one slice per class
            values = values[..., 1]
        return values, float(base[-1])

    def _raw(self, X) -> np.ndarray:
        return np.asarray(self._shap.shap_values(self._prep.transform(X) if self._pre else X))

    def explain(self, x, top: int = 8) -> dict:
        """Largest contributors for one transaction, signed and human-readable."""
        values, base = self.shap_values(x)
        v, x = values[0], np.ravel(x)
        order = np.argsort(-np.abs(v))[:top]
        names = self.model.feature_names
        return {
            "base_value": base,
            "model_output": float(base + v.sum()),
            "contributions": [{
                "feature": names[i], "label": FEATURES.get(names[i], names[i]),
                "value": float(x[i]), "display_value": format_value(names[i], float(x[i])),
                "shap_value": float(v[i]),
                "direction": "increases_risk" if v[i] > 0 else "decreases_risk",
            } for i in order],
        }
