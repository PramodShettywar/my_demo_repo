"""Evaluation for rare-event classification. Accuracy is omitted on purpose: always predicting
"legitimate" would score above 99%."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def choose_threshold(y: np.ndarray, score: np.ndarray, max_fpr: float, beta: float = 2.0) -> float:
    """Highest-F-beta threshold whose false-positive rate stays within `max_fpr`.

    beta=2 values recall over precision; the FPR cap protects analyst capacity and customers.
    """
    y, score = np.asarray(y), np.asarray(score)
    order = np.argsort(-score, kind="stable")
    s, hits = score[order], y[order]
    tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
    last_of_tie = np.r_[s[1:] != s[:-1], True]  # a threshold can only fall between distinct scores
    prec, rec, fpr = tp / (tp + fp), tp / max(hits.sum(), 1), fp / max((1 - hits).sum(), 1)
    b2 = beta**2
    f = (1 + b2) * prec * rec / np.maximum(b2 * prec + rec, 1e-12)
    f[~last_of_tie | (fpr > max_fpr)] = -1
    if f.max() < 0:  # nothing satisfies the cap: alert on nothing
        return float(np.nextafter(s[0], np.inf))
    return float(s[int(np.argmax(f))])


def recall_at_fpr(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Best recall achievable while keeping FPR at or below `target`."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= target].max())


def evaluate(y, score, threshold: float, amount=None) -> dict:
    """All headline metrics at one operating threshold, plus threshold-free ones."""
    y, score = np.asarray(y).astype(int), np.asarray(score)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    out = {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision": precision,
        "recall": recall,  # identical to the fraud detection rate by count
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "false_positive_rate": fp / max(fp + tn, 1),
        "recall_at_fpr_0.1pct": recall_at_fpr(y, score, 0.001),
        "recall_at_fpr_0.5pct": recall_at_fpr(y, score, 0.005),
        "false_alerts_per_fraud_caught": fp / max(tp, 1),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "threshold": float(threshold),
    }
    if amount is not None:
        amount = np.asarray(amount, dtype=float)
        out["fraud_value_detection_rate"] = float(amount[(y == 1) & (pred == 1)].sum() / max(amount[y == 1].sum(), 1e-9))
    return out


def bootstrap_pr_auc(y, score, n: int = 200, seed: int = 0) -> list[float]:
    """95% interval for PR-AUC. Resamples frauds and legitimate rows separately."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(average_precision_score(y[idx], score[idx]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def curves(y, score, points: int = 120) -> dict:
    """PR and ROC curves thinned for plotting."""
    p, r, _ = precision_recall_curve(y, score)
    fpr, tpr, _ = roc_curve(y, score)
    grid = np.linspace(0, 1, points)
    # Precision at recall >= g: interpolated the standard, non-optimistic way.
    order = np.argsort(r, kind="stable")
    r_s, p_s = r[order], np.maximum.accumulate(p[order][::-1])[::-1]
    pr = [[round(float(g), 4), round(float(p_s[min(np.searchsorted(r_s, g), len(r_s) - 1)]), 4)] for g in grid]
    x = np.r_[0, np.geomspace(1e-5, 1, points)]
    roc = [[float(f"{g:.3g}"), round(float(np.interp(g, fpr, tpr)), 4)] for g in x]
    return {"pr": pr, "roc": roc}
