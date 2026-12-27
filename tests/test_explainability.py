"""Tests de régression pour l'explicabilité de la composante d'anomalie (M2)."""

import pytest

from fraud_detection.services.alerts import explain_decision


def test_explain_decision_anomaly_triggered_alert():
    cfg = {"alpha": 0.95, "seuils": {"moyen": 7.6, "eleve": 12.6, "critique": 67.9}, "bornes_anomalie": [0.4231, 0.6133]}
    # fraud_pts = 100 * 0.95 * 0.05 = 4.75 (< 7.6)
    # anom_pts  = 100 * 0.05 * 0.70 = 3.50
    # total     = 8.25 (>= 7.6)
    res = explain_decision(0.05, 0.70, 8.25, cfg)
    assert res["contribution_fraude"] == pytest.approx(4.75)
    assert res["contribution_anomalie"] == pytest.approx(3.50)
    assert res["alerte_sans_anomalie"] is False
    assert res["declenchee_par_anomalie"] is True
    assert res["score_anomalie_brut_estime"] == pytest.approx(0.4231 + 0.70 * (0.6133 - 0.4231), abs=1e-4)
    assert "composante d'anomalie" in res["resume"]
    assert res["type_explication"] == "regle_calcul"


def test_explain_decision_fraud_sufficient_alert():
    cfg = {"alpha": 0.95, "seuils": {"moyen": 7.6}}
    # fraud_pts = 100 * 0.95 * 0.20 = 19.0 (>= 7.6)
    res = explain_decision(0.20, 0.50, 21.5, cfg)
    assert res["alerte_sans_anomalie"] is True
    assert res["declenchee_par_anomalie"] is False
    assert res["score_anomalie_brut_estime"] is None
    assert "maintenue sans" in res["resume"]


def test_explain_decision_clipped_anomaly_has_no_raw_estimate():
    cfg = {"alpha": 0.95, "seuils": {"moyen": 7.6}, "bornes_anomalie": [0.4231, 0.6133]}
    assert explain_decision(0.1, 0.0, 9.5, cfg)["score_anomalie_brut_estime"] is None
    assert explain_decision(0.1, 1.0, 14.5, cfg)["score_anomalie_brut_estime"] is None


def test_explain_decision_legacy_configuration_without_alpha():
    res = explain_decision(0.1, 0.5, 12.0, {})
    assert res["contribution_fraude"] is None
    assert res["declenchee_par_anomalie"] is None
    assert res["type_explication"] == "regle_calcul"


def test_alert_api_exposes_decision_breakdown(api, headers, analysed):
    auth = headers("analyste")
    alert_id = next(r["alerte_id"] for r in analysed["resultats"] if r["alerte_id"])
    alert = api.get(f"/api/v1/alerts/{alert_id}", headers=auth).json()
    decision = alert["explication_decision"]
    assert decision["type_explication"] == "regle_calcul"
    assert decision["contribution_fraude"] is not None
    assert decision["contribution_anomalie"] is not None
    assert decision["seuil_moyen"] is not None
    assert isinstance(decision["declenchee_par_anomalie"], bool)
    assert isinstance(decision["alerte_sans_anomalie"], bool)
    assert decision["bornes_anomalie"] is not None
    assert (decision["contribution_fraude"] + decision["contribution_anomalie"]) == pytest.approx(alert["score_risque"], abs=0.2)
