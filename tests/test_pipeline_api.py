"""Page Pipeline : la trace passe par le vrai code et retrouve le score enregistré."""

import pytest

from fraud_detection.db.session import get_engine, init_db


def test_replaying_an_imported_transaction_gives_the_stored_score(api, headers, analysed):
    auth = headers("analyste")
    samples = api.get("/api/v1/pipeline/examples", headers=auth).json()
    assert len(samples) >= 2
    for sample in samples:
        if sample["niveau"] == "invalide":
            continue
        r = api.post("/api/v1/pipeline/trace", json=sample["transaction"], headers=auth).json()
        assert r["score_risque"] == pytest.approx(sample["score_enregistre"], abs=1e-3)
        assert r["niveau"] == sample["niveau"]


def test_trace_runs_every_step_and_writes_nothing(api, headers, analysed):
    auth = headers("analyste")
    before = api.get("/api/v1/pipeline", headers=auth).json()["production"]
    sample = api.get("/api/v1/pipeline/examples", headers=auth).json()[0]["transaction"]
    r = api.post("/api/v1/pipeline/trace", json=sample, headers=auth).json()
    assert [s["etape"] for s in r["etapes"]] == [
        "reception", "validation", "historique", "variables", "modele", "modele", "modele", "anomalie", "fusion", "explication",
    ]  # fmt: skip
    assert all(s["duree_ms"] >= 0 for s in r["etapes"])
    assert api.get("/api/v1/pipeline", headers=auth).json()["production"] == before


def test_invalid_row_stops_at_validation(api, headers, analysed):
    auth = headers("analyste")
    sample = api.get("/api/v1/pipeline/examples", headers=auth).json()[-1]["transaction"]
    r = api.post("/api/v1/pipeline/trace", json=sample, headers=auth).json()
    assert r["acceptee"] is False and r["etapes"][-1]["etape"] == "validation"


def test_supervisor_sees_the_overview_but_no_client_data(api, headers, analysed):
    auth = headers("superviseur")
    assert api.get("/api/v1/pipeline", headers=auth).status_code == 200
    assert api.get("/api/v1/pipeline/examples", headers=auth).status_code == 403


def test_alert_shows_the_opinion_of_each_model(api, headers, analysed):
    auth, run = headers("analyste"), analysed
    alert_id = next(r["alerte_id"] for r in run["resultats"] if r["alerte_id"])
    alert = api.get(f"/api/v1/alerts/{alert_id}", headers=auth).json()
    assert set(alert["modeles"]) == set(alert["poids_modeles"]) == {"xgboost_sans_ponderation", "random_forest", "reseau_keras"}


def test_existing_database_receives_the_new_column(api):
    from sqlalchemy import inspect, text

    with get_engine().begin() as conn:
        conn.execute(text("ALTER TABLE analyses DROP COLUMN modeles"))
    init_db()
    init_db()
    assert "modeles" in {c["name"] for c in inspect(get_engine()).get_columns("analyses")}
