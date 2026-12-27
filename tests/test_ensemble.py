"""Vote XGBoost + forêt aléatoire + Keras : calcul, sauvegarde et explication."""

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection.features.build import FEATURES
from fraud_detection.models.ensemble import EnsembleClassifier, KerasClassifier, raw_logit, shapley
from fraud_detection.models.training import vote_weights


def test_production_model_is_the_three_model_vote(trained):
    bundle = trained[0]
    assert isinstance(bundle.classifier, EnsembleClassifier)
    assert [type(m).__name__ for m in bundle.classifier.models] == ["XGBClassifier", "RandomForestClassifier", "KerasClassifier"]
    assert sum(bundle.weights.values()) == pytest.approx(1)
    assert min(bundle.weights.values()) >= 0.2


def test_probability_is_the_calibrated_weighted_vote(trained):
    bundle, _, _, data = trained
    x = data.iloc[2200:2300]
    members = bundle.member_probabilities(x)
    vote = sum(bundle.weights[name] * p for name, p in members.items())
    expected = bundle.calibrator.predict_proba(raw_logit(vote))[:, 1]
    np.testing.assert_allclose(bundle.fraud_probability(x), expected, atol=1e-9)
    assert all(np.ptp(p) > 0 for p in members.values())  # chaque modèle distingue les opérations


def test_every_member_changes_the_decision(trained):
    bundle, _, _, data = trained
    z = bundle.preprocessor.transform(data.iloc[2200:2300][FEATURES])
    ensemble = bundle.classifier
    full = ensemble.predict_proba(z)[:, 1]
    for i in range(3):
        weights = [w if j != i else 0 for j, w in enumerate(ensemble.weights)]
        without = EnsembleClassifier(ensemble.names, ensemble.models, ensemble.calibrators, weights).predict_proba(z)[:, 1]
        assert np.abs(without - full).max() > 1e-4


def test_saved_bundle_gives_identical_scores(trained, tmp_path):
    bundle, _, _, data = trained
    joblib.dump(bundle, tmp_path / "b.joblib")
    x = data.iloc[2200:2250]
    pd.testing.assert_frame_equal(joblib.load(tmp_path / "b.joblib").score(x), bundle.score(x))


def test_explanation_sums_to_the_model_output(trained):
    bundle, _, _, data = trained
    x = data.iloc[2200:2206]
    total = bundle.contributions(x).sum(axis=1).to_numpy()
    reference = pd.DataFrame([bundle.reference_row])
    gap = raw_logit(bundle.fraud_probability(x)).ravel() - raw_logit(bundle.fraud_probability(reference))[0, 0]
    np.testing.assert_allclose(total, gap, atol=1e-6)


def test_shapley_is_exact_on_a_linear_function():
    x = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 5.0]], dtype=object)
    reference = np.array([1.0, 0.0, 1.0], dtype=object)
    values = shapley(lambda r: r.astype(float) @ [2.0, -1.0, 0.5], x, reference, rounds=2)
    np.testing.assert_allclose(values, (x.astype(float) - [1, 0, 1]) * [2.0, -1.0, 0.5])


def test_keras_network_learns_and_uses_weights():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(1500, 4))
    y = (z[:, 0] * z[:, 1] > 0).astype(int)  # relation non linéaire
    model = KerasClassifier(layers=(32, 16), dropout=0, learning_rate=0.01, batch_size=64, epochs=12).fit(z, y)
    assert ((model.predict_proba(z)[:, 1] > 0.5) == y).mean() > 0.85
    assert model.history[-1] < model.history[0]
    biased = KerasClassifier(layers=(8,), epochs=8, batch_size=64, learning_rate=0.01).fit(z, y, np.where(y == 1, 1.0, 0.01))
    assert biased.predict_proba(z)[:, 1].mean() > 0.8


def test_vote_weights_respect_the_minimum_share():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.2).astype(int)
    good = np.clip(y * 0.6 + rng.random(600) * 0.4, 0, 1)
    weights, result = vote_weights({"a": good, "b": rng.random(600), "c": rng.random(600)}, y, 3, 0.2)
    assert weights == [0.6, 0.2, 0.2] and result["cv_pr_auc_mean"] > 0.5
