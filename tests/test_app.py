"""Intégration interface -> API -> base -> modèle, sans navigateur."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).parents[1] / "app" / "main.py")
PAGES = {
    "administrateur": ["dashboard", "alerts", "imports", "assistant", "history", "model", "pipeline", "admin"],
    "analyste": ["alerts", "assistant", "pipeline"],
    "superviseur": ["dashboard", "alerts", "history", "model", "pipeline"],
}


@pytest.fixture
def app(api, monkeypatch):
    from ui import client

    class Bridge:
        def request(self, method, path, **kwargs):
            return api.request(method, f"/api/v1{path}", **kwargs)

    monkeypatch.setattr(client, "_http", lambda: Bridge())

    def login(role: str) -> AppTest:
        at = AppTest.from_file(MAIN, default_timeout=60).run()
        at.text_input[0].input(f"{role}@test.ma")
        at.text_input[1].input(f"motdepasse-{role}")
        at.button[0].click().run()
        assert "token" in at.session_state
        return at

    return login


def healthy(at: AppTest) -> AppTest:
    assert not at.exception, at.exception
    return at


def test_wrong_password_shows_the_api_message(app, api):
    at = AppTest.from_file(MAIN, default_timeout=60).run()
    at.text_input[0].input("analyste@test.ma")
    at.text_input[1].input("faux")
    at.button[0].click().run()
    assert at.error[0].value == "Adresse e-mail ou mot de passe incorrect."


@pytest.mark.parametrize("role", PAGES)
def test_every_page_renders(app, analysed, role):
    at = healthy(app(role))
    for page in PAGES[role]:
        healthy(at.switch_page(f"views/{page}.py").run())
        assert not at.error, (page, [e.value for e in at.error])


def test_empty_database_is_explained(app):
    at = healthy(app("superviseur"))
    assert "Aucune analyse" in at.info[0].value


def test_analyst_confirms_an_alert(app, api, headers, analysed):
    at = app("analyste")
    healthy(at.switch_page("views/alerts.py").run())
    confirm = next(b for b in at.button if b.label == "Confirmer")
    healthy(confirm.click().run())
    assert "commentaire est requis" in at.error[0].value
    at.text_area[0].input("Client contacté, opération non reconnue").run()
    healthy(next(b for b in at.button if b.label == "Confirmer").click().run())
    done = api.get("/api/v1/alerts", headers=headers("analyste"), params={"statut": "confirmee"}).json()
    assert done["total"] == 1 and done["alertes"][0]["commentaire"].startswith("Client contacté")


def test_supervisor_cannot_decide(app, analysed):
    at = app("superviseur")
    healthy(at.switch_page("views/alerts.py").run())
    assert not any(b.label == "Confirmer" for b in at.button)


def test_analyst_runs_the_pipeline_live(app, analysed):
    at = app("analyste")
    healthy(at.switch_page("views/pipeline.py").run())
    at.toggle[0].set_value(False)
    healthy(next(b for b in at.button if b.label == "Exécuter le pipeline").click().run())
    text = " ".join(m.value for m in at.markdown)
    assert "Avis du modèle XGBoost" in text and "Avis du modèle Forêt aléatoire" in text and "Avis du modèle Réseau Keras" in text
    assert "Score enregistré lors de l'analyse du lot" in " ".join(c.value for c in at.caption)

    invalid = next(o for o in at.selectbox[0].options if "invalide" in o)
    at.selectbox[0].select(invalid).run()
    healthy(next(b for b in at.button if b.label == "Exécuter le pipeline").click().run())
    assert "n'atteint jamais les modèles" in at.error[0].value
