import copy
import dataclasses

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from fraud_detection.config import load_params
from fraud_detection.features.build import FEATURES
from fraud_detection.models.bundle import levels_from_score, make_preprocessor
from fraud_detection.models.drift import compute_drift, reference_profile
from fraud_detection.models.training import choose_thresholds, fit_classifier, rule_baseline, select_candidate


def test_model_beats_baseline(trained):
    bundle, _, _, data = trained
    valid = data.iloc[2200:]
    y = valid["is_fraud"]
    assert average_precision_score(y, bundle.score(valid)["score_risque"]) > average_precision_score(y, rule_baseline(valid))


def test_score_follows_the_specified_formula(trained):
    bundle, _, _, data = trained
    x = data.iloc[2200:]
    s = bundle.score(x, alpha=0.7)
    assert s["probabilite_fraude"].between(0, 1).all() and s["score_anomalie"].between(0, 1).all()
    np.testing.assert_allclose(s["score_risque"], 100 * (0.7 * s["probabilite_fraude"] + 0.3 * s["score_anomalie"]))


def test_level_boundaries():
    t = {"moyen": 10, "eleve": 40, "critique": 70}
    levels = levels_from_score(np.array([0, 9.9, 10, 39.9, 40, 70, 100]), t)
    assert list(levels) == ["faible", "faible", "moyen", "moyen", "eleve", "critique", "critique"]


def test_thresholds_are_ordered_and_reach_target_recall():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    score = np.clip(rng.normal(20 + 50 * y, 15), 0, 100)
    cfg = {"target_recall_moyen": 0.9, "target_precision_eleve": 0.5, "target_precision_critique": 0.9}
    t = choose_thresholds(y, score, cfg)
    assert 0 < t["moyen"] < t["eleve"] < t["critique"] <= 99
    assert (score[y == 1] >= t["moyen"]).mean() >= 0.89


@pytest.mark.parametrize(("xgb", "expected"), [(0.75, "x"), (0.70, "r")])
def test_preference_applies_only_within_tolerance(xgb, expected):
    cfg = {
        "candidates": {"r": {"kind": "random_forest"}, "x": {"kind": "xgboost"}},
        "preferred_kind": "xgboost",
        "tolerance": 0.02,
    }
    assert select_candidate(cfg, {"r": {"cv_pr_auc_mean": 0.76}, "x": {"cv_pr_auc_mean": xgb}}) == expected


def test_contributions_add_up_to_the_model_output(trained):
    import xgboost as xgb

    bundle, _, _, data = trained
    bundle = dataclasses.replace(bundle, classifier=bundle.classifier.models[0])  # XGBoost seul, comme le modèle v1
    x = data.iloc[2200:2230]
    z = bundle.preprocessor.transform(x[FEATURES])
    booster = bundle.classifier.get_booster()
    margin = booster.predict(xgb.DMatrix(z), output_margin=True)
    bias = booster.predict(xgb.DMatrix(z), pred_contribs=True)[:, -1]
    np.testing.assert_allclose(bundle.contributions(x).sum(axis=1) + bias, margin, atol=1e-3)


def test_explanations_are_sorted_and_readable(trained):
    bundle, _, _, data = trained
    factors = bundle.explain(data.iloc[2200:2203], top=4)
    assert len(factors) == 3 and all(len(f) == 4 for f in factors)
    values = [abs(f["contribution"]) for f in factors[0]]
    assert values == sorted(values, reverse=True)


def test_drift_detects_a_shift_only_when_there_is_one(trained):
    data = trained[3]
    x = data[FEATURES]
    profile = reference_profile(x.iloc[:2000])
    assert all(d["psi"] < 0.1 for d in compute_drift(profile, x.iloc[2000:]))
    shifted = x.iloc[2000:].assign(log_montant=lambda d: d["log_montant"] + 2)
    assert compute_drift(profile, shifted)[0] | {"psi": 0} == {
        "variable": "log_montant", "libelle": "Montant de l'opération", "psi": 0, "etat": "derive",
    }  # fmt: skip
    assert compute_drift(profile, x.iloc[:50]) == []


SINGLE = [k for k, v in load_params()["train"]["candidates"].items() if v["kind"] != "ensemble"]


@pytest.mark.parametrize("name", SINGLE)
def test_every_candidate_trains_with_weights_and_explains(name, trained):
    data = trained[3].iloc[:1200]
    spec = copy.deepcopy(load_params()["train"]["candidates"][name])
    for key in ("n_estimators", "max_iter", "epochs"):
        if key in spec["params"] and spec["kind"] != "logistic":
            spec["params"][key] = 10
    pre = make_preprocessor().fit(data[FEATURES])
    weight = np.where(np.arange(len(data)) < 800, 1.0, 0.2)
    model = fit_classifier(spec, pre.transform(data[FEATURES]), data["is_fraud"].to_numpy(int), 0, weight)
    proba = model.predict_proba(pre.transform(data[FEATURES]))[:, 1]
    assert proba.shape == (1200,) and ((proba >= 0) & (proba <= 1)).all()
    if spec.get("explicable", True):
        bundle = dataclasses.replace(trained[0], preprocessor=pre, classifier=model)
        assert bundle.contributions(data[FEATURES].head(3)).shape[0] == 3


def test_unexplainable_candidate_is_never_selected():
    cfg = {"candidates": {"knn": {"kind": "knn", "explicable": False}, "x": {"kind": "xgboost"}}, "preferred_kind": "xgboost"}
    assert select_candidate(cfg, {"knn": {"cv_pr_auc_mean": 0.99}, "x": {"cv_pr_auc_mean": 0.5}}) == "x"
