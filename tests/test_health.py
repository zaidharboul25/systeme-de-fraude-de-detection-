"""Tests des sondes de vivacité (/health) et de disponibilité (/ready)."""

from fraud_detection.api import main as api_main


def test_health_is_ok_even_before_model_loads(api, monkeypatch):
    monkeypatch.setitem(api_main._model_state, "ready", False)
    monkeypatch.setitem(api_main._model_state, "version", None)
    monkeypatch.setitem(api_main._model_state, "error", None)
    r = api.get("/health")
    assert r.status_code == 200
    assert r.json()["statut"] == "ok"


def test_ready_returns_503_when_model_not_loaded(api, monkeypatch):
    monkeypatch.setitem(api_main._model_state, "ready", False)
    monkeypatch.setitem(api_main._model_state, "version", None)
    monkeypatch.setitem(api_main._model_state, "error", None)
    r = api.get("/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["statut"] == "indisponible"
    assert body["db"] == "ok"
    assert body["modele"] == "non_charge"


def test_ready_returns_503_with_error_type_when_preload_failed(api, monkeypatch):
    monkeypatch.setitem(api_main._model_state, "ready", False)
    monkeypatch.setitem(api_main._model_state, "version", None)
    monkeypatch.setitem(api_main._model_state, "error", "FileNotFoundError")
    r = api.get("/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["detail"] == "FileNotFoundError"


def test_ready_returns_200_when_model_loaded(api, monkeypatch):
    monkeypatch.setitem(api_main._model_state, "ready", True)
    monkeypatch.setitem(api_main._model_state, "version", "1.0.0+test")
    monkeypatch.setitem(api_main._model_state, "error", None)
    r = api.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["statut"] == "pret"
    assert body["db"] == "ok"
    assert body["modele"] == "charge"
    assert body["version_modele"] == "1.0.0+test"
