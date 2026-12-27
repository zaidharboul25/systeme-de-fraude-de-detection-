"""Environnement de test isolé : données générées, petit modèle entraîné et base SQLite temporaire.

Les tests ne dépendent ni des fichiers suivis par DVC ni du modèle livré : ils tournent en CI.
"""

import copy
import os
import tempfile
from pathlib import Path

os.environ.update(
    {
        "APP_ENV": "test",
        "JWT_SECRET": "secret-de-test-" * 4,
        "DATABASE_URL": f"sqlite:///{Path(tempfile.mkdtemp()).as_posix()}/test.db",
        "MLFLOW_TRACKING_URI": f"sqlite:///{Path(tempfile.mkdtemp()).as_posix()}/mlflow.db",
        "OLLAMA_URL": "",
    }
)

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection.config import load_params
from fraud_detection.features.build import build_features, category_medians
from fraud_detection.models.training import train_bundle


def make_transactions(n: int, seed: int = 0, start: str = "2026-01-01", days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < 0.05
    ts = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.integers(0, days * 86_400, n)), unit="s")
    df = pd.DataFrame(
        {
            "id_transaction": [f"tx-{seed}-{i}" for i in range(n)],
            "ts": ts.astype("datetime64[ns]"),
            "id_client": [f"C{i:06d}" for i in rng.integers(1, 200, n)],
            "id_commercant": [f"M{i:05d}" for i in rng.integers(1, 50, n)],
            "categorie": rng.choice(["restauration", "voyage", "sante"], n),
            "montant": np.round(rng.lognormal(4.5, 0.6, n) * np.where(fraud, 12, 1), 2),
            "canal": rng.choice(["mobile", "en_ligne"], n),
            "ville": rng.choice(["Rabat", "Fès"], n),
            "pays": np.where(fraud & (rng.random(n) < 0.6), "FR", "MA"),
            "type_carte": "debit",
            "is_fraud": fraud.astype(int),
        }
    )
    return df


@pytest.fixture(scope="session")
def clients() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id_client": [f"C{i:06d}" for i in range(1, 201)],
            "ville": ["Rabat", "Fès"] * 100,
            "segment": "standard",
            "date_inscription": pd.Timestamp("2020-01-01"),
            "age": 35,
        }
    )


@pytest.fixture(scope="session")
def small_params() -> dict:
    params = copy.deepcopy(load_params())
    candidates = params["train"]["candidates"]
    names = ("logistic_regression", "xgboost_sans_ponderation", "random_forest", "reseau_keras", "vote_trois_modeles")
    keep = {k: candidates[k] for k in names}
    keep["xgboost_sans_ponderation"]["params"]["n_estimators"] = 40
    keep["random_forest"]["params"]["n_estimators"] = 30
    keep["reseau_keras"]["params"].update(epochs=4, batch_size=128, layers=[16])
    params["train"].update(candidates=keep, cv_folds=2, tolerance=1.0)
    params["anomaly"].update(n_estimators=40, max_samples=256)
    return params


@pytest.fixture(scope="session")
def trained(clients, small_params):
    df = make_transactions(3000)
    medians = category_medians(df)
    data = build_features(df, clients, medians)
    data["ts"], data["is_fraud"] = df["ts"], df["is_fraud"]
    bundle, results, study = train_bundle(data.iloc[:2200], data.iloc[2200:], medians, small_params, "test")
    return bundle, results, study, data


@pytest.fixture
def api(trained, clients, monkeypatch):
    from fraud_detection.api import main
    from fraud_detection.api.deps import limiter
    from fraud_detection.api.main import app
    from fraud_detection.db.models import Base
    from fraud_detection.db.session import get_engine, new_session
    from fraud_detection.services import auth, scoring

    empty = pd.DataFrame({"id_transaction": [], "ts": pd.to_datetime([]), "id_client": [], "montant": []})
    monkeypatch.setattr(main, "preload", lambda: None)  # le modèle de test est déjà en mémoire
    monkeypatch.setattr(scoring, "load_bundle", lambda number: trained[0])
    monkeypatch.setattr(scoring, "reference_clients", lambda: clients)
    monkeypatch.setattr(scoring, "reference_history", lambda: empty)
    version = {"numero": 1, "version": "test", "alias": ["champion"], "cree_le": "2026-12-01T10:00:00", "metriques": {}}
    monkeypatch.setattr(scoring, "list_versions", lambda: [version])
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())
    limiter.reset()
    with new_session() as db:
        for role in ("administrateur", "analyste", "superviseur"):
            auth.create_user(db, role.title(), f"{role}@test.ma", f"motdepasse-{role}", role, None)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def headers(api):
    def get(role: str) -> dict:
        r = api.post("/api/v1/auth/login", json={"email": f"{role}@test.ma", "mot_de_passe": f"motdepasse-{role}"})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    return get


@pytest.fixture
def csv_bytes() -> bytes:
    return make_transactions(400, seed=7, start="2026-05-01", days=20).drop(columns="is_fraud").to_csv(index=False).encode()


@pytest.fixture
def analysed(api, headers, csv_bytes) -> dict:
    h = headers("analyste")
    lot = api.post("/api/v1/transactions/import", headers=h, files={"file": ("lot.csv", csv_bytes)}).json()
    r = api.post("/api/v1/analysis/run", headers=h, json={"lot_id": lot["lot_id"]})
    assert r.status_code == 201, r.text
    return r.json()
