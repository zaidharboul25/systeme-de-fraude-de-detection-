import httpx
import pytest

from fraud_detection.config import get_settings
from fraud_detection.services import rag


@pytest.mark.parametrize(
    ("question", "section"),
    [
        ("Quels points vérifier pour examiner une alerte ?", "Points à vérifier en premier"),
        ("Que signifie le score d'anomalie ?", "Score d'anomalie"),
        ("Qui peut rouvrir une alerte résolue ?", "Résoudre et rouvrir une alerte"),
        ("Comment contacter le client ?", "Contacter le client"),
        ("Que faire pour un retrait au distributeur ?", "Retrait inhabituel au distributeur"),
        ("Combien de temps garder un export ?", "Export des résultats"),
        ("Quand écarter une alerte ?", "Écarter une alerte"),
        ("opération à l'étranger", "Opération à l'étranger"),
    ],
)
def test_retrieval_finds_the_right_section(question, section):
    assert rag.answer(question)["sources"][0]["section"] == section


ALERT = {"categorie": "voyage", "canal": "en_ligne", "facteurs": [], "id_client": "C004216", "id_transaction": "tx-secret"}


def test_llm_receives_context_without_identifiers(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return httpx.Response(200, json={"message": {"content": "Réponse [1]"}}, request=httpx.Request("POST", url))

    monkeypatch.setattr(get_settings(), "ollama_url", "http://llm")
    monkeypatch.setattr(rag.httpx, "post", fake_post)
    r = rag.answer("Quand écarter une alerte ?", ALERT)
    assert r["mode"] == "llm_local" and r["reponse"] == "Réponse [1]"
    assert "C004216" not in str(sent) and "tx-secret" not in str(sent)


def test_llm_failure_falls_back(monkeypatch):
    def down(*_, **__):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(get_settings(), "ollama_url", "http://llm")
    monkeypatch.setattr(rag.httpx, "post", down)
    assert rag.answer("Quand écarter une alerte ?")["mode"] == "extractif"
