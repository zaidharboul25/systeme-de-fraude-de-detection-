"""Tests de régression pour l'optimisation de pipeline.trace() et les alertes hors distribution."""

from unittest.mock import patch

import pandas as pd
import pytest

from fraud_detection.db.session import new_session
from fraud_detection.features.build import FEATURES, NUMERIC, build_features
from fraud_detection.services import pipeline, scoring


def test_trace_does_not_repeat_bundle_score_or_anomaly(api, headers, analysed):
    auth = headers("analyste")
    sample = api.get("/api/v1/pipeline/examples", headers=auth).json()[0]["transaction"]
    bundle = scoring.load_bundle(None)

    # First call warms up once for this version
    with new_session() as db:
        first = pipeline.trace(db, sample)

    with (
        new_session() as db,
        patch.object(bundle, "score", side_effect=AssertionError("redundant bundle.score call")),
        patch.object(bundle, "anomaly_score", side_effect=AssertionError("redundant bundle.anomaly_score call")),
    ):
        second = pipeline.trace(db, sample)

    assert second["score_risque"] == pytest.approx(first["score_risque"], abs=1e-6)
    assert second["niveau"] == first["niveau"]
    assert second["acceptee"] is True
    assert [s["etape"] for s in second["etapes"]] == [
        "reception", "validation", "historique", "variables", "modele", "modele", "modele", "anomalie", "fusion", "explication",
    ]  # fmt: skip


def test_trace_detects_extreme_values_without_changing_score(trained, clients):
    bundle = trained[0]
    tx = pd.DataFrame(
        [
            {
                "id_transaction": "OOD-1",
                "ts": pd.to_datetime("2026-06-11T10:22:29"),
                "id_client": "T003789",
                "id_commercant": "M00001",
                "categorie": "restauration",
                "montant": 333355.82,
                "canal": "carte_presente",
                "ville": "Tanger",
                "pays": "FR",
                "type_carte": "inconnue",
            }
        ]
    )
    history = pd.DataFrame(
        [{"id_transaction": "PAST-1", "ts": pd.to_datetime("2026-05-11T11:34:08"), "id_client": "T003789", "montant": 150.0}]
    )
    x = build_features(tx, clients, bundle.category_medians, history)
    z = bundle.preprocessor.transform(x[FEATURES])
    warnings = pipeline.detect_extreme_values(x.iloc[0], z, bundle)
    flagged_vars = {w["variable"] for w in warnings}
    assert "ratio_montant_categorie" in flagged_vars
    assert "ratio_montant_client" in flagged_vars
    assert "log_montant" in flagged_vars
    assert any(w["borne_atteinte"] for w in warnings)


def test_normal_transaction_has_no_extreme_value_warnings(trained):
    bundle = trained[0]
    ref = pd.DataFrame([bundle.reference_row])
    z = bundle.preprocessor.transform(ref[FEATURES])
    # Reference row is the typical legitimate transaction -> no z >= 6.0 or clipping
    warnings = pipeline.detect_extreme_values(ref.iloc[0], z, bundle)
    assert warnings == []
    assert all(abs(z[0, i]) < 6.0 for i in range(len(NUMERIC)))


def test_trace_matches_bundle_score_exactly(api, headers, analysed):
    auth = headers("analyste")
    samples = api.get("/api/v1/pipeline/examples", headers=auth).json()
    for sample in samples:
        if sample["niveau"] == "invalide":
            continue
        r = api.post("/api/v1/pipeline/trace", json=sample["transaction"], headers=auth).json()
        assert r["score_risque"] == pytest.approx(sample["score_enregistre"], abs=1e-3)
        assert r["niveau"] == sample["niveau"]
