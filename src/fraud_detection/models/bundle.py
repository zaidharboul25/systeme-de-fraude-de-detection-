"""Artefact de scoring : prétraitement, classifieur calibré, Isolation Forest, fusion et seuils."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_detection.features.build import CATEGORICAL, FEATURES, LABELS, NUMERIC
from fraud_detection.models.ensemble import EnsembleClassifier, apply_calibration, raw_logit, shapley

LEVELS = ["faible", "moyen", "eleve", "critique"]


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def levels_from_score(score: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    cuts = [thresholds["moyen"], thresholds["eleve"], thresholds["critique"]]
    return np.array(LEVELS, dtype=object)[np.searchsorted(cuts, score, side="right")]


@dataclass
class FraudBundle:
    version: str
    model_name: str
    preprocessor: ColumnTransformer
    classifier: object
    calibrator: object
    anomaly: object
    anomaly_bounds: tuple[float, float]
    alpha: float
    thresholds: dict[str, float]
    category_medians: dict[str, float]
    drift_profile: dict = field(default_factory=dict)
    reference_row: dict = field(default_factory=dict)  # opération légitime typique, point de départ des explications

    # -- scores -----------------------------------------------------------------
    def fraud_probability(self, x: pd.DataFrame) -> np.ndarray:
        raw = self.classifier.predict_proba(self.preprocessor.transform(x[FEATURES]))[:, 1]
        return apply_calibration(self.calibrator, raw)

    def member_probabilities(self, x: pd.DataFrame) -> dict[str, np.ndarray]:
        """Avis de chaque modèle ; un modèle seul est son propre et unique membre."""
        if isinstance(self.classifier, EnsembleClassifier):
            return self.classifier.member_probabilities(self.preprocessor.transform(x[FEATURES]))
        return {self.model_name: self.fraud_probability(x)}

    @property
    def weights(self) -> dict[str, float]:
        if isinstance(self.classifier, EnsembleClassifier):
            return dict(zip(self.classifier.names, self.classifier.weights, strict=True))
        return {self.model_name: 1.0}

    def anomaly_score(self, x: pd.DataFrame) -> np.ndarray:
        raw = -self.anomaly.score_samples(self.preprocessor.transform(x[FEATURES]))
        low, high = self.anomaly_bounds
        return np.clip((raw - low) / (high - low), 0, 1)

    def score(self, x: pd.DataFrame, alpha: float | None = None, thresholds: dict | None = None) -> pd.DataFrame:
        """Score = 100 x (alpha x P_fraude + beta x A_normalisé), avec beta = 1 - alpha."""
        a = self.alpha if alpha is None else alpha
        p, anomaly = self.fraud_probability(x), self.anomaly_score(x)
        risk = 100 * (a * p + (1 - a) * anomaly)
        return pd.DataFrame(
            {
                "probabilite_fraude": p,
                "score_anomalie": anomaly,
                "score_risque": risk,
                "niveau": levels_from_score(risk, thresholds or self.thresholds),
            },
            index=x.index,
        )

    # -- explicabilité ----------------------------------------------------------
    def contributions(self, x: pd.DataFrame) -> pd.DataFrame:
        """Contributions SHAP (log-odds du classifieur) regroupées par variable d'origine."""
        if isinstance(self.classifier, EnsembleClassifier):
            return self._ensemble_contributions(x)
        z = self.preprocessor.transform(x[FEATURES])
        kind = type(self.classifier).__name__
        if kind == "XGBClassifier":
            import xgboost as xgb

            values = self.classifier.get_booster().predict(xgb.DMatrix(z), pred_contribs=True)[:, :-1]
        elif hasattr(self.classifier, "coef_"):
            values = z * self.classifier.coef_[0]  # variables numériques centrées : effet par rapport à la moyenne
        else:
            import shap

            values = shap.TreeExplainer(self.classifier).shap_values(z)
            if isinstance(values, list):
                values = values[1]
            elif np.ndim(values) == 3:
                values = values[..., 1]
        groups = list(NUMERIC)
        for col, cats in zip(CATEGORICAL, self.preprocessor.named_transformers_["cat"].categories_, strict=True):
            groups += [col] * len(cats)
        return pd.DataFrame(values, index=x.index, columns=groups).T.groupby(level=0).sum().T

    def _ensemble_contributions(self, x: pd.DataFrame, rounds: int = 4) -> pd.DataFrame:
        """Shapley sur le vote complet, en log-odds : explique les trois modèles ensemble, et non un seul."""
        groups: dict[str, list[str]] = {}
        for column in FEATURES:  # l'heure (sin/cos) varie d'un bloc
            groups.setdefault(LABELS[column], []).append(column)
        columns = list(groups.values())

        def pack(frame: pd.DataFrame) -> np.ndarray:
            out = np.empty((len(frame), len(columns)), dtype=object)
            for j, names in enumerate(columns):
                values = list(frame[names].itertuples(index=False, name=None))
                for i, value in enumerate(values):
                    out[i, j] = value
            return out

        def predict(rows: np.ndarray) -> np.ndarray:
            data = {}
            for j, names in enumerate(columns):
                for name, values in zip(names, zip(*rows[:, j], strict=True), strict=True):
                    data[name] = values
            return raw_logit(self.fraud_probability(pd.DataFrame(data))).ravel()

        values = shapley(predict, pack(x), pack(pd.DataFrame([self.reference_row]))[0], rounds)
        return pd.DataFrame(values, index=x.index, columns=[names[0] for names in columns])

    def explain(self, x: pd.DataFrame, top: int = 6) -> list[list[dict]]:
        contrib = self.contributions(x)
        labels = [LABELS[c] for c in contrib.columns]  # l'heure (sin/cos) est présentée une seule fois
        by_label = contrib.T.groupby(labels).sum().T
        names, matrix = np.array(by_label.columns), by_label.to_numpy()
        out = []
        for row in matrix:
            idx = np.argsort(-np.abs(row))[:top]
            out.append([{"facteur": str(names[i]), "contribution": round(float(row[i]), 4)} for i in idx])
        return out


def calibrate(raw: np.ndarray, y: np.ndarray):
    """Calibration sigmoïde (Platt) sur des prédictions hors échantillon."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=1e6).fit(raw_logit(raw), y)


__all__ = ["FraudBundle", "LEVELS", "calibrate", "levels_from_score", "make_preprocessor"]
