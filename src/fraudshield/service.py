"""Application service: loads the trained artefacts and answers every scoring question."""

import json
import threading
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import Settings
from .explain.explainer import Explainer, format_probability
from .explain.patterns import PATTERNS, match_patterns, recommend
from .features.engine import FEATURE_NAMES, FeatureEngine
from .models.champion import ChampionModel
from .storage.db import Store, iso

DISCLAIMER = ("This is a model prediction, not confirmed fraud. Only an analyst decision of "
              "CONFIRMED_FRAUD records fraud as established.")
MAX_AHEAD = pd.Timedelta(days=7)


class ArtifactsMissing(RuntimeError):
    """Raised when the platform has not been built yet."""


class ChronologyError(ValueError):
    """Raised when a transaction would arrive out of time order."""


class FraudService:
    """Thread-safe facade over the model, feature engine, explainer and store."""

    def __init__(self, cfg: Settings):
        paths = [cfg.artifacts_dir / "champion.joblib", cfg.artifacts_dir / "engine.joblib", cfg.db_path]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise ArtifactsMissing(f"missing {missing}; run `python -m fraudshield.cli build` first")
        self.cfg = cfg
        self.store = Store(cfg.db_path)
        self.model = ChampionModel.load(paths[0])
        if self.model.feature_names != FEATURE_NAMES:
            raise ArtifactsMissing("artefacts were built with a different feature set; rebuild")
        state = joblib.load(paths[1])
        self.engine: FeatureEngine = state["engine"]
        self.explainer = Explainer(self.model, state["background"])
        self._lock = threading.Lock()
        # Transactions accepted through the API since the build are replayed, so state survives restarts.
        for t in self.store.api_transactions():
            self.engine.update(t)

    # ----------------------------------------------------------------- scoring
    def now(self) -> pd.Timestamp:
        """Latest moment the feature engine knows about (the demo's "current time")."""
        return pd.Timestamp(self.engine.clock, unit="s")

    def score(self, txn: dict, commit: bool) -> dict:
        """Score one new transaction; `commit` also stores it and updates behavioural state."""
        with self._lock:
            now = self.now().ceil("s")  # the store keeps whole seconds
            ts = pd.Timestamp(txn["timestamp"]).ceil("s") if txn.get("timestamp") else now + pd.Timedelta(minutes=1)
            if ts < now:
                raise ChronologyError(f"timestamp {iso(ts)} precedes the latest processed transaction ({iso(now)})")
            if ts > now + MAX_AHEAD:
                raise ChronologyError(f"timestamp {iso(ts)} is more than 7 days after {iso(now)}")
            txn = {**txn, "timestamp": iso(ts)}
            if txn.get("account_age_days") is None:
                txn["account_age_days"] = self._account_age(txn["customer_id"], ts)
            x = np.array(list(self.engine.compute(txn).values()), dtype=np.float32)
            p = float(self.model.predict_proba(x.reshape(1, -1))[0])
            assessment = self._assess(x, p)
            txn["txn_id"] = f"A{uuid.uuid4().hex[:10].upper()}"
            txn |= {"source": "api", "probability": p, "risk": assessment["risk"], "model_version": self.model.version,
                    "pattern": assessment["pattern"]}
            if commit:
                self.store.insert_scored(txn, x)
                self.engine.update(txn)
        return {"transaction": {**txn, "review_status": "UNREVIEWED"}, "committed": commit, "assessment": assessment}

    def _account_age(self, customer_id: str, ts: pd.Timestamp) -> int:
        """Carry the age forward from the customer's last known transaction (0 for a new customer)."""
        with self.store.connect() as con:
            row = con.execute("SELECT account_age_days a, timestamp t FROM transactions WHERE customer_id = ? "
                              "ORDER BY timestamp DESC LIMIT 1", (customer_id,)).fetchone()
        return int(row["a"] + (ts - pd.Timestamp(row["t"])).days) if row else 0

    def _assess(self, x: np.ndarray, p: float) -> dict:
        """Everything an analyst needs about one score."""
        risk = self.model.risk_band(p)
        patterns = match_patterns(dict(zip(FEATURE_NAMES, x.tolist(), strict=True)))
        exp = self.explainer.explain(x)
        alert = risk != "LOW"
        pattern = (patterns[0]["pattern"] if patterns else "unusual_behaviour") if alert else None
        return {
            "fraud_probability": p, "risk": risk, "is_alert": alert, "alert_threshold": self.model.threshold,
            "model_version": self.model.version, "pattern": pattern, "patterns": patterns if alert else [],
            "summary": self._summary(p, risk, exp["contributions"], pattern),
            "explanation": exp, "recommendation": recommend(risk, patterns), "disclaimer": DISCLAIMER,
        }

    def _summary(self, p: float, risk: str, contributions: list[dict], pattern: str | None) -> str:
        """One-paragraph explanation generated only from the SHAP output."""
        up = [c for c in contributions if c["direction"] == "increases_risk"][:3]
        why = "; ".join(f"{c['label'][0].lower()}{c['label'][1:]} ({c['display_value']})" for c in up)
        if risk == "LOW":
            return f"Not flagged: predicted fraud probability {format_probability(p)} is below the {self.model.threshold:.1%} alert threshold."
        text = f"Flagged {risk}: predicted fraud probability {format_probability(p)} exceeds the {self.model.threshold:.1%} alert threshold."
        if why:
            text += f" Main drivers: {why}."
        return text + (f" Closest known pattern: {PATTERNS[pattern].lower()}." if pattern else "")

    # -------------------------------------------------------------- investigate
    def detail(self, txn_id: str) -> dict | None:
        """Stored transaction plus its assessment, rebuilt from the exact features that were scored."""
        txn = self.store.get(txn_id)
        if txn is None:
            return None
        x = self.store.features(txn_id)
        return {"transaction": txn, "assessment": self._assess(x, txn["probability"]) if x is not None else None,
                "reviews": self.store.reviews(txn_id)}

    def metrics(self) -> dict[str, dict]:
        """Evaluation reports by dataset name."""
        found = {}
        for f in sorted(Path(self.cfg.reports_dir).glob("metrics_*.json")):
            r = json.loads(f.read_text())
            found[r["dataset"]] = r
        return found
