"""Métriques d'évaluation adaptées à des classes très déséquilibrées."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score


def at_threshold(y: np.ndarray, flagged: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, flagged.astype(int), labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision), "rappel": float(recall), "f1": float(f1),
        "vp": int(tp), "fp": int(fp), "fn": int(fn), "vn": int(tn),
    }  # fmt: skip


def precision_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    return float(y[np.argsort(-score, kind="stable")[:k]].mean())


def ranking(y: np.ndarray, score: np.ndarray) -> dict:
    return {"pr_auc": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score))}


def bootstrap_pr_auc(y: np.ndarray, score: np.ndarray, seed: int, n: int = 500) -> list[float]:
    """Intervalle de confiance à 95 % : le test compte peu de fraudes, l'incertitude doit être visible."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].any():
            values.append(average_precision_score(y[idx], score[idx]))
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def calibration_table(y: np.ndarray, p: np.ndarray) -> list[dict]:
    edges = np.array([0, 0.01, 0.05, 0.2, 0.5, 0.8, 1.0001])
    bucket = np.digitize(p, edges[1:-1])
    return [
        {
            "tranche": f"{edges[b]:.0%} à {min(edges[b + 1], 1):.0%}",
            "n": int((bucket == b).sum()),
            "proba_moyenne": float(p[bucket == b].mean()),
            "taux_observe": float(y[bucket == b].mean()),
        }
        for b in range(len(edges) - 1)
        if (bucket == b).any()
    ]


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(brier_score_loss(y, p))
