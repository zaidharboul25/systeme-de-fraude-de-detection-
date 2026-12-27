"""Suivi de dérive par indice de stabilité de population (PSI)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.features.build import CATEGORICAL, LABELS

# Exclues du PSI : variables qui croissent mécaniquement avec le temps.
TIME_BOUND = {"nb_historique", "anciennete_jours", "log_minutes_depuis_precedente", "ratio_montant_client"}
MIN_ROWS = 200


def reference_profile(x: pd.DataFrame, bins: int = 10) -> dict:
    profile = {}
    for col in x.columns:
        if col in TIME_BOUND:
            continue
        if col in CATEGORICAL:
            freq = x[col].value_counts(normalize=True)
            profile[col] = {"valeurs": list(freq.index), "freq": freq.tolist()}
        else:
            edges = np.unique(np.quantile(x[col], np.linspace(0, 1, bins + 1)[1:-1]))
            counts = np.bincount(np.searchsorted(edges, x[col], side="right"), minlength=len(edges) + 1)
            profile[col] = {"bornes": edges.tolist(), "freq": (counts / len(x)).tolist()}
    return profile


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def compute_drift(profile: dict, x: pd.DataFrame) -> list[dict]:
    """PSI par variable. Repères usuels : < 0,10 stable ; 0,10 à 0,25 à surveiller ; > 0,25 dérive."""
    if len(x) < MIN_ROWS:
        return []
    out = []
    for col, ref in profile.items():
        if "bornes" in ref:
            idx = np.searchsorted(np.array(ref["bornes"]), x[col], side="right")
            actual = np.bincount(idx, minlength=len(ref["freq"])) / len(x)
            expected = np.array(ref["freq"])
        else:
            actual = x[col].value_counts(normalize=True).reindex(ref["valeurs"]).fillna(0).to_numpy()
            actual = np.append(actual, max(0.0, 1 - actual.sum()))
            expected = np.append(ref["freq"], 0.0)
        value = psi(expected, actual)
        state = "stable" if value < 0.10 else "a_surveiller" if value < 0.25 else "derive"
        out.append({"variable": col, "libelle": LABELS[col], "psi": round(value, 4), "etat": state})
    return sorted(out, key=lambda d: -d["psi"])
