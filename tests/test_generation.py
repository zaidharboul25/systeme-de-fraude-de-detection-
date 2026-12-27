"""Données générées : cohérence, reproductibilité et absence de fuite vers la mesure."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from fraud_detection.config import load_params
from fraud_detection.features.build import FEATURES
from fraud_detection.models import training
from fraud_detection.pipeline.generate import Generator

CATEGORIES = [
    "restauration", "alimentation", "carburant", "vetements", "services",
    "retrait_distributeur", "electronique", "sante", "jeux_en_ligne", "voyage",
]  # fmt: skip
CITIES = ["Casablanca", "Rabat", "Fès", "Tanger"]


@pytest.fixture(scope="module")
def sources():
    rng = np.random.default_rng(0)
    n = 4000
    clients = pd.DataFrame(
        {
            "id_client": [f"C{i:06d}" for i in range(400)],
            "ville": rng.choice(CITIES, 400),
            "segment": "standard",
            "date_inscription": pd.Timestamp("2020-01-01"),
            "age": rng.integers(20, 70, 400),
        }
    )
    owner = rng.integers(0, 400, n)
    reference = pd.DataFrame(
        {
            "ts": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 119 * 86400, n), "s"),
            "id_client": clients["id_client"].to_numpy()[owner],
            "categorie": rng.choice(CATEGORIES, n),
            "montant": rng.lognormal(5, 0.7, n),
            "canal": rng.choice(["carte_presente", "en_ligne", "mobile", "distributeur"], n),
            "ville": clients["ville"].to_numpy()[owner],
            "pays": rng.choice(["MA", "FR", "ES"], n, p=[0.93, 0.04, 0.03]),
            "type_carte": rng.choice(["debit", "credit"], n),
            "is_fraud": 0,
        }
    )
    merchants = pd.DataFrame({"id_commercant": [f"M{i}" for i in range(50)], "categorie": CATEGORIES * 5})
    return reference, clients, merchants


def generate(sources, seed=1, prefix="G"):
    cfg = load_params()["generation"] | {"clients": 1000}
    return Generator(*sources, cfg, seed, prefix).run()


def test_generated_rows_are_coherent(sources):
    tx, clients = generate(sources)
    assert tx["id_transaction"].is_unique
    assert not tx.isna().any().any()
    assert tx["ts"].is_monotonic_increasing and (tx["montant"] > 0).all()
    assert set(tx["id_client"]) <= set(clients["id_client"])
    assert not set(clients["id_client"]) & set(sources[1]["id_client"])
    assert 0.005 < tx["is_fraud"].mean() < 0.04
    assert set(tx.loc[tx["is_fraud"] == 0, "scenario"]) == {"habituel", "voyage_legitime"}


def test_known_artefacts_are_not_reproduced(sources):
    tx, _ = generate(sources)
    merchant_category = tx["id_commercant"].map(sources[2].set_index("id_commercant")["categorie"])
    assert (merchant_category == tx["categorie"]).all()
    assert (tx.loc[tx["is_fraud"] == 1, "ts"].dt.second == 0).mean() < 0.1


def test_generation_is_reproducible_and_seeded(sources):
    first, again, other = generate(sources), generate(sources), generate(sources, seed=2, prefix="T")
    pd.testing.assert_frame_equal(first[0], again[0])
    assert not set(first[0]["id_transaction"]) & set(other[0]["id_transaction"])
    assert not set(first[1]["id_client"]) & set(other[1]["id_client"])


def test_cross_validation_never_trains_on_future_generated_rows(trained, small_params, monkeypatch):
    data = trained[3].iloc[:2200].reset_index(drop=True)
    extra = data.sample(500, random_state=0)
    folds = list(TimeSeriesSplit(n_splits=2).split(data))
    seen = []
    original = training.with_generated

    def spy(x, y, past, weight):
        seen.append(past["ts"].max())
        return original(x, y, past, weight)

    monkeypatch.setattr(training, "with_generated", spy)
    spec = small_params["train"]["candidates"]["logistic_regression"]
    _, oof = training.cross_validate(spec, data[FEATURES], data["is_fraud"].to_numpy(int), 2, 0, data["ts"], extra, 0.2)
    assert len(oof) == len(data)  # seules les lignes d'origine sont mesurées
    assert all(last < data["ts"].iloc[test[0]] for last, (_, test) in zip(seen, folds, strict=True))


def test_generated_rows_carry_reduced_weight():
    x = pd.DataFrame(np.zeros((3, len(FEATURES))), columns=FEATURES)
    x2, y2, w = training.with_generated(x, np.array([0, 1, 0]), x.iloc[:2].assign(is_fraud=1), 0.2)
    assert len(x2) == 5 and list(y2) == [0, 1, 0, 1, 1] and list(w) == [1, 1, 1, 0.2, 0.2]
    assert training.with_generated(x, np.zeros(3), None, 0.2)[2] is None


def test_application_serves_the_champion_not_the_last_training(tmp_path, monkeypatch):
    from fraud_detection.services import scoring

    monkeypatch.setattr(scoring, "MODELS", tmp_path)
    (tmp_path / "bundle.joblib").touch()
    assert scoring._local_path().name == "bundle.joblib"
    (tmp_path / "champion.joblib").touch()
    assert scoring._local_path().name == "champion.joblib"
