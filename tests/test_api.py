import csv
import io

import pytest
from conftest import make_transactions

V1 = "/api/v1"


def upload(api, h, content, name="lot.csv"):
    return api.post(f"{V1}/transactions/import", headers=h, files={"file": (name, content)})


# --- Authentification et droits ---------------------------------------------------
def test_login_failure_is_generic(api):
    for email in ("analyste@test.ma", "personne@test.ma"):
        r = api.post(f"{V1}/auth/login", json={"email": email, "mot_de_passe": "mauvais"})
        assert r.status_code == 401
        assert r.json()["error"]["message"] == "Adresse e-mail ou mot de passe incorrect."


def test_login_is_rate_limited(api):
    codes = [api.post(f"{V1}/auth/login", json={"email": "a@b.ma", "mot_de_passe": "x"}).status_code for _ in range(10)]
    assert codes[:8] == [401] * 8 and codes[8:] == [429] * 2


@pytest.mark.parametrize(
    "path", ["alerts", "dashboard/summary", "models/metrics", "users", "analysis/1", "alerts/export", "audit"]
)
def test_everything_requires_a_token(api, path):
    assert api.get(f"{V1}/{path}").status_code == 401
    assert api.get(f"{V1}/{path}", headers={"Authorization": "Bearer faux"}).status_code == 401


@pytest.mark.parametrize(
    ("role", "method", "path", "body", "expected"),
    [
        ("superviseur", "post", "analysis/run", {"lot_id": 1}, 403),
        ("superviseur", "patch", "alerts/1", {"commentaire": "x"}, 403),
        ("superviseur", "post", "assistant/query", {"question": "que faire ?"}, 403),
        ("analyste", "patch", "models/config", {"alpha": 0.5}, 403),
        ("analyste", "post", "users", {}, 403),
        ("analyste", "get", "users", None, 403),
        ("analyste", "get", "audit", None, 403),
        ("superviseur", "get", "dashboard/summary", None, 200),
    ],
)
def test_role_matrix(api, headers, role, method, path, body, expected):
    kwargs = {"json": body} if body is not None else {}
    assert getattr(api, method)(f"{V1}/{path}", headers=headers(role), **kwargs).status_code == expected


def test_deactivated_account_loses_access_at_once(api, headers):
    admin, analyst = headers("administrateur"), headers("analyste")
    assert api.patch(f"{V1}/users/2", headers=admin, json={"actif": False}).status_code == 200
    assert api.get(f"{V1}/alerts", headers=analyst).status_code == 401


def test_last_admin_is_protected_and_passwords_never_leak(api, headers):
    admin = headers("administrateur")
    assert api.patch(f"{V1}/users/1", headers=admin, json={"role": "analyste"}).status_code == 409
    r = api.post(
        f"{V1}/users", headers=admin, json={"nom": "Ali", "email": "ali@test.ma", "mot_de_passe": "court", "role": "analyste"}
    )
    assert r.status_code == 422 and "court" not in r.text
    assert "hash" not in api.get(f"{V1}/users", headers=admin).text


# --- Import -----------------------------------------------------------------------
def test_import_errors(api, headers, monkeypatch):
    h = headers("analyste")
    assert upload(api, h, b"a,b\n1,2\n").status_code == 422
    assert upload(api, h, b"MZ", "virus.exe").status_code == 422
    from fraud_detection.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert upload(api, h, b"abc").status_code == 413


def test_reimport_is_detected(api, headers, csv_bytes):
    h = headers("analyste")
    assert upload(api, h, csv_bytes).status_code == 201
    r = upload(api, h, csv_bytes)
    assert r.status_code == 422
    assert r.json()["error"]["details"]["rejets"] == {"deja_importee": 400}


# --- Analyse ----------------------------------------------------------------------
def test_analysis_flow(api, headers, analysed):
    h = headers("analyste")
    assert analysed["nb_transactions"] == 400
    assert sum(analysed["niveaux"].values()) == 400
    assert analysed["nb_alertes"] == 400 - analysed["niveaux"]["faible"] > 0
    top = analysed["resultats"][0]
    assert top["facteurs"] and top["version_modele"] == "test"
    assert api.post(f"{V1}/analysis/run", headers=h, json={"lot_id": 1}).status_code == 409
    assert api.post(f"{V1}/analysis/run", headers=h, json={"lot_id": 99}).status_code == 404

    kpi = api.get(f"{V1}/dashboard/summary", headers=h).json()
    assert kpi["alertes"] == analysed["nb_alertes"] == sum(kpi["par_statut"].values())
    assert sum(d["transactions"] for d in kpi["serie"]) == 400
    assert sum(d["n"] for d in kpi["distribution_scores"]) == 400


def test_client_history_spans_batches(api, headers, trained, clients):
    """Un second lot doit tenir compte des opérations du premier."""
    from fraud_detection.features.build import build_features

    h = headers("analyste")
    df = make_transactions(300, seed=3, start="2026-05-01", days=10).drop(columns="is_fraud")
    for i, part in enumerate((df.iloc[:200], df.iloc[200:]), 1):
        assert upload(api, h, part.to_csv(index=False).encode()).status_code == 201
        run = api.post(f"{V1}/analysis/run", headers=h, json={"lot_id": i}).json()
    expected = trained[0].score(build_features(df, clients, trained[0].category_medians))["score_risque"].iloc[200:].max()
    assert run["resultats"][0]["score_risque"] == pytest.approx(expected)


# --- Alertes ----------------------------------------------------------------------
def test_filters_sort_and_pagination(api, headers, analysed):
    h = headers("analyste")
    page = api.get(f"{V1}/alerts", headers=h, params={"limit": 5, "tri": "montant", "ordre": "asc"}).json()
    amounts = [a["montant"] for a in page["alertes"]]
    assert page["total"] == analysed["nb_alertes"] and len(amounts) == 5 and amounts == sorted(amounts)
    critical = api.get(f"{V1}/alerts", headers=h, params={"niveau": "critique", "limit": 500}).json()
    assert critical["total"] == analysed["niveaux"]["critique"]
    assert {a["niveau"] for a in critical["alertes"]} <= {"critique"}
    assert api.get(f"{V1}/alerts", headers=h, params={"date_debut": "2027-01-01"}).json()["total"] == 0
    assert api.get(f"{V1}/alerts", headers=h, params={"niveau": "inconnu"}).status_code == 422


def test_alert_workflow(api, headers, analysed):
    h, admin = headers("analyste"), headers("administrateur")

    def patch(who, **body):
        return api.patch(f"{V1}/alerts/1", headers=who, json=body)

    assert patch(h, statut="resolue", commentaire="x").status_code == 400  # étape sautée
    assert patch(h, statut="confirmee").status_code == 400  # commentaire absent
    assert patch(h, assigne_a=3).status_code == 400  # superviseur non assignable
    r = patch(h, statut="confirmee", commentaire="Client contacté", assigne_a=2)
    assert r.status_code == 200 and r.json()["assigne_nom"] == "Analyste"
    assert patch(h, statut="resolue").status_code == 200
    assert patch(h, statut="a_examiner").status_code == 403
    r = patch(admin, statut="a_examiner").json()
    assert [e["nouveau_statut"] for e in r["historique"]] == ["a_examiner", "resolue", "confirmee"]
    assert api.get(f"{V1}/alerts/99999", headers=h).status_code == 404


def test_supervisor_sees_masked_clients(api, headers, analysed):
    h = headers("superviseur")
    assert "•" in api.get(f"{V1}/alerts/1", headers=h).json()["id_client"]
    assert api.get(f"{V1}/alerts/1", headers=h).json()["transitions"] == []
    assert "•" in api.get(f"{V1}/alerts/export", headers=h).text


def test_export_matches_filters_and_neutralises_formulas(api, headers, analysed):
    h = headers("analyste")
    api.patch(f"{V1}/alerts/1", headers=h, json={"commentaire": "=1+1"})
    r = api.get(f"{V1}/alerts/export", headers=h)
    rows = list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert len(rows) == analysed["nb_alertes"]
    assert "'=1+1" in {row["commentaire"] for row in rows}


# --- Modèle, assistant et audit ---------------------------------------------------
def test_configuration_applies_to_next_analyses(api, headers):
    admin = headers("administrateur")
    url = f"{V1}/models/config"
    assert api.patch(url, headers=admin, json={"seuils": {"moyen": 50, "eleve": 40, "critique": 90}}).status_code == 400
    assert api.patch(url, headers=admin, json={"alpha": 1.5}).status_code == 422
    assert api.patch(url, headers=admin, json={"numero_registre": 42}).status_code == 404
    r = api.patch(url, headers=admin, json={"alpha": 0.6, "seuils": {"moyen": 97, "eleve": 98, "critique": 99}}).json()
    assert r["alpha"] == 0.6 and r["personnalisee"]
    upload(api, admin, make_transactions(100, seed=9).to_csv(index=False).encode())
    run = api.post(f"{V1}/analysis/run", headers=admin, json={"lot_id": 1}).json()
    configuration = run["configuration"]
    assert sum(configuration.pop("poids_modeles").values()) == pytest.approx(1)
    assert configuration == {"alpha": 0.6, "seuils": {"moyen": 97, "eleve": 98, "critique": 99}}
    assert not api.patch(url, headers=admin, json={"reinitialiser": True}).json()["personnalisee"]


def test_assistant_cites_sources_and_admits_ignorance(api, headers, analysed):
    h = headers("analyste")
    r = api.post(
        f"{V1}/assistant/query", headers=h, json={"question": "Comment reconnaître un test de carte ?", "alerte_id": 1}
    ).json()
    assert r["sources"][0]["section"].startswith("Test de carte") and "[1]" in r["reponse"]
    r = api.post(f"{V1}/assistant/query", headers=h, json={"question": "Recette tajine poulet citron"}).json()
    assert r["mode"] == "aucun_resultat" and r["sources"] == []


def test_audit_records_actions_without_personal_data(api, headers, analysed):
    text = api.get(f"{V1}/audit", headers=headers("administrateur")).text
    assert '"import"' in text and '"analyse"' in text
    assert "C0000" not in text and "motdepasse" not in text


def test_unexpected_errors_stay_generic(api, headers, monkeypatch):
    from fraud_detection.services import dashboard

    def boom(*_):
        raise RuntimeError("detail interne")

    monkeypatch.setattr(dashboard, "summary", boom)
    r = api.get(f"{V1}/dashboard/summary", headers=headers("analyste"))
    assert r.status_code == 500 and "detail interne" not in r.text
