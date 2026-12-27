"""Entraînement : candidats, validation croisée temporelle, calibration, fusion et seuils."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import has_fit_parameter
from xgboost import XGBClassifier

from fraud_detection.features.build import CATEGORICAL, FEATURES, NUMERIC
from fraud_detection.models.bundle import FraudBundle, calibrate, make_preprocessor
from fraud_detection.models.drift import reference_profile
from fraud_detection.models.ensemble import EnsembleClassifier, KerasClassifier, apply_calibration


def rule_baseline(x: pd.DataFrame) -> np.ndarray:
    """Baseline métier : proportion de règles simples déclenchées."""
    rules = [
        x["est_nuit"] == 1,
        x["hors_pays"] == 1,
        x["hors_ville_client"] == 1,
        x["ratio_montant_categorie"] > 5,
        x["nb_10min"] >= 2,
    ]
    return np.mean([r.to_numpy(float) for r in rules], axis=0)


def make_classifier(spec: dict, y: np.ndarray, seed: int):
    params = dict(spec["params"])
    kind = spec["kind"]
    if kind == "logistic":
        return LogisticRegression(random_state=seed, **params)
    if kind == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    if kind == "xgboost":
        if spec.get("positive_weight") == "sqrt":
            params["scale_pos_weight"] = float(np.sqrt((y == 0).sum() / max((y == 1).sum(), 1)))
        return XGBClassifier(random_state=seed, n_jobs=-1, tree_method="hist", eval_metric="aucpr", **params)
    if kind == "keras":
        return KerasClassifier(seed=seed, **params)
    if kind == "extra_trees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=-1, **params)
    if kind == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    if kind == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if kind == "neural_network":
        return MLPClassifier(random_state=seed, **params)
    if kind == "knn":
        return KNeighborsClassifier(n_jobs=-1, **params)
    if kind == "naive_bayes":
        return GaussianNB(**params)
    raise ValueError(f"Type de modèle inconnu : {kind}")


def fit_classifier(spec: dict, z: np.ndarray, y: np.ndarray, seed: int, weight: np.ndarray | None = None):
    ratio = spec.get("undersample_ratio")
    if ratio:
        rng = np.random.default_rng(seed)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        neg = rng.choice(neg, size=min(len(neg), ratio * len(pos)), replace=False)
        idx = np.sort(np.concatenate([pos, neg]))
        z, y = z[idx], y[idx]
        weight = None if weight is None else weight[idx]
    model = make_classifier(spec, y, seed)
    if weight is not None and not has_fit_parameter(model, "sample_weight"):
        # Algorithme sans pondération (k plus proches voisins) : une ligne de poids 0,2 est gardée une fois sur cinq.
        keep = np.random.default_rng(seed).random(len(y)) < weight
        return model.fit(z[keep], y[keep])
    return model.fit(z, y, sample_weight=weight) if weight is not None else model.fit(z, y)


def with_generated(x, y, extra: pd.DataFrame | None, weight: float):
    """Ajoute les lignes générées, à poids réduit. Sans elles, les poids valent None."""
    if extra is None or not len(extra):
        return x, y, None
    weights = np.concatenate([np.ones(len(x)), np.full(len(extra), weight)])
    return pd.concat([x, extra[FEATURES]], ignore_index=True), np.concatenate([y, extra["is_fraud"].to_numpy(int)]), weights


def cross_validate(
    spec: dict, x: pd.DataFrame, y: np.ndarray, folds: int, seed: int, ts=None, extra=None, weight: float = 1.0
) -> tuple[dict, np.ndarray]:
    """Validation à fenêtre croissante ; `x` doit être trié par date. Retourne aussi les prédictions OOF.

    Les lignes générées (`extra`) antérieures au pli servent à l'apprentissage ; la mesure ne porte
    que sur des transactions d'origine.
    """
    oof = np.full(len(y), np.nan)
    scores = []
    for train_idx, test_idx in TimeSeriesSplit(n_splits=folds).split(x):
        past = None if extra is None else extra[extra["ts"] < ts.iloc[test_idx[0]]]
        xt, yt, w = with_generated(x.iloc[train_idx], y[train_idx], past, weight)
        pre = make_preprocessor().fit(xt)
        model = fit_classifier(spec, pre.transform(xt), yt, seed, w)
        oof[test_idx] = model.predict_proba(pre.transform(x.iloc[test_idx]))[:, 1]
        scores.append(average_precision_score(y[test_idx], oof[test_idx]))
    seen = ~np.isnan(oof)
    return {
        "cv_pr_auc_mean": float(np.mean(scores)),
        "cv_pr_auc_std": float(np.std(scores)),
        "cv_roc_auc": float(roc_auc_score(y[seen], oof[seen])),
    }, oof


def vote_weights(probabilities: dict[str, np.ndarray], y: np.ndarray, folds: int, minimum: float) -> tuple[list[float], dict]:
    """Poids du vote : meilleure PR-AUC moyenne sur les plis, par pas de 0,1.

    `minimum` garantit à chaque modèle une part réelle dans la décision.
    """
    parts = [test for _, test in TimeSeriesSplit(n_splits=folds).split(y)]
    matrix = np.column_stack(list(probabilities.values()))
    options = [
        [k / 10 for k in combo]
        for combo in product(range(max(1, round(10 * minimum)), 11), repeat=matrix.shape[1])
        if sum(combo) == 10
    ]

    def scores(weights: list[float]) -> list[float]:
        return [average_precision_score(y[idx], matrix[idx] @ weights) for idx in parts]

    best = max(options, key=lambda w: (np.mean(scores(w)), -max(w)))  # à égalité, le vote le plus équilibré
    seen = np.concatenate(parts)
    values = scores(best)
    return best, {
        "cv_pr_auc_mean": float(np.mean(values)),
        "cv_pr_auc_std": float(np.std(values)),
        "cv_roc_auc": float(roc_auc_score(y[seen], matrix[seen] @ best)),
    }


def typical_row(x: pd.DataFrame, y: np.ndarray) -> dict:
    """Opération légitime typique : médianes et modalités les plus fréquentes, à 14 h."""
    legit = x[y == 0]
    row = {c: float(legit[c].median()) for c in NUMERIC} | {c: legit[c].mode().iloc[0] for c in CATEGORICAL}
    angle = 2 * np.pi * 14 / 24
    return row | {"heure_sin": float(np.sin(angle)), "heure_cos": float(np.cos(angle))}


def choose_thresholds(y: np.ndarray, score: np.ndarray, cfg: dict) -> dict:
    """Seuils issus de la validation.

    moyen    : rappel visé, pour ne pas manquer de fraude ;
    élevé    : à partir de là, au moins une alerte sur deux est une fraude ;
    critique : F1 maximal, ou précision visée si elle est plus exigeante.
    """
    precision, recall, cuts = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]

    def first_above(target: float) -> float:
        below = np.flatnonzero((precision < target) & (recall >= 0.2))
        return float(cuts[min(below[-1] + 1, len(cuts) - 1)]) if len(below) else float(cuts[0])

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    moyen = float(cuts[np.flatnonzero(recall >= cfg["target_recall_moyen"])[-1]])
    eleve = max(first_above(cfg["target_precision_eleve"]), moyen + 5)
    critique = max(float(cuts[np.argmax(f1)]), first_above(cfg["target_precision_critique"]), eleve + 5)
    return {"moyen": round(moyen, 1), "eleve": round(eleve, 1), "critique": round(min(critique, 99.0), 1)}


def select_candidate(cfg: dict, results: dict) -> str:
    """Meilleure PR-AUC croisée, avec préférence documentée pour la famille la plus explicable."""

    def pr_auc(name: str) -> float:
        return results[name]["cv_pr_auc_mean"]

    allowed = [n for n in results if cfg["candidates"][n].get("explicable", True)]
    best = max(allowed, key=pr_auc)
    close = [
        n
        for n in allowed
        if cfg["candidates"][n]["kind"] == cfg.get("preferred_kind") and pr_auc(n) >= pr_auc(best) - cfg.get("tolerance", 0)
    ]
    return max(close, key=pr_auc) if close else best


def train_bundle(train: pd.DataFrame, valid: pd.DataFrame, medians: dict, params: dict, version: str, extra=None):
    """Entraîne l'ensemble et retourne (bundle, résultats par candidat, étude de fusion)."""
    seed = params["seed"]
    train = train.sort_values("ts", kind="stable").reset_index(drop=True)
    x, y = train[FEATURES], train["is_fraud"].to_numpy(int)
    xv, yv = valid[FEATURES], valid["is_fraud"].to_numpy(int)

    weight = params["generation"]["poids"] if extra is not None else 1.0
    results, oofs = {}, {}
    candidates, folds = params["train"]["candidates"], params["train"]["cv_folds"]
    single = {n: s for n, s in candidates.items() if s["kind"] != "ensemble"}
    for name, spec in single.items():
        results[name], oofs[name] = cross_validate(spec, x, y, params["train"]["cv_folds"], seed, train["ts"], extra, weight)
    votes = {}
    for name, spec in candidates.items():
        if spec["kind"] == "ensemble":
            known = ~np.isnan(oofs[spec["membres"][0]])
            calibrators = {m: calibrate(oofs[m][known], y[known]) for m in spec["membres"]}
            calibrated = {m: np.full(len(y), np.nan) for m in spec["membres"]}
            for m in spec["membres"]:
                calibrated[m][known] = apply_calibration(calibrators[m], oofs[m][known])
            weights, results[name] = vote_weights(calibrated, y, folds, spec["poids_minimal"])
            oofs[name] = np.column_stack(list(calibrated.values())) @ weights
            votes[name] = (calibrators, weights)
    best = select_candidate(params["train"], results)

    xt, yt, w = with_generated(x, y, extra, weight)
    pre = make_preprocessor().fit(xt)
    zt = pre.transform(xt)
    if best in votes:
        calibrators, weights = votes[best]
        members = candidates[best]["membres"]
        models = [fit_classifier(candidates[m], zt, yt, seed, w) for m in members]
        classifier = EnsembleClassifier(list(members), models, [calibrators[m] for m in members], weights)
    else:
        classifier = fit_classifier(candidates[best], zt, yt, seed, w)
    z = pre.transform(x)  # calibration, anomalies et dérive : données d'origine seulement
    seen = ~np.isnan(oofs[best])
    calibrator = calibrate(oofs[best][seen], y[seen])

    a = params["anomaly"]
    forest = IsolationForest(
        n_estimators=a["n_estimators"], max_samples=min(a["max_samples"], len(x)), random_state=seed, n_jobs=-1
    ).fit(z)  # aucun label utilisé
    raw = -forest.score_samples(z)
    bounds = (float(np.quantile(raw, a["low_quantile"])), float(np.quantile(raw, a["high_quantile"])))

    bundle = FraudBundle(
        version=version,
        model_name=best,
        preprocessor=pre,
        classifier=classifier,
        calibrator=calibrator,
        anomaly=forest,
        anomaly_bounds=bounds,
        alpha=1.0,
        thresholds={"moyen": 25.0, "eleve": 50.0, "critique": 75.0},
        category_medians=medians,
        drift_profile=reference_profile(x),
        reference_row=typical_row(x, y),
    )

    f = params["fusion"]
    p, anomaly = bundle.fraud_probability(xv), bundle.anomaly_score(xv)
    steps = int(round(1 / f["alpha_grid_step"]))
    study = [
        {
            "alpha": round(i / steps, 4),
            "pr_auc": float(average_precision_score(yv, i / steps * p + (1 - i / steps) * anomaly)),
        }
        for i in range(steps + 1)
    ]
    target = max(s["pr_auc"] for s in study) - f["tolerance"]
    bundle.alpha = min(s["alpha"] for s in study if s["pr_auc"] >= target)
    risk = 100 * (bundle.alpha * p + (1 - bundle.alpha) * anomaly)
    bundle.thresholds = choose_thresholds(yv, risk, f)
    return bundle, results, study
