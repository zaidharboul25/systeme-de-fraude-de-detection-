"""Client HTTP : l'interface passe toujours par l'API, jamais directement par la base ou le modèle."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


class ApiError(Exception):
    def __init__(self, message: str, details=None):
        super().__init__(message)
        self.message, self.details = message, details


@st.cache_resource
def _http() -> httpx.Client:
    return httpx.Client(base_url=f"{API_URL}/api/v1", timeout=180)


def call(method: str, path: str, *, raw: bool = False, **kwargs):
    token = st.session_state.get("token")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if "params" in kwargs:
        kwargs["params"] = {k: v for k, v in kwargs["params"].items() if v not in (None, "", [])}
    try:
        response = _http().request(method, path, headers=headers, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError("L'API est injoignable. Vérifiez qu'elle est démarrée, puis réessayez.") from exc
    if response.is_success:
        return response.content if raw else response.json()
    try:
        error = response.json()["error"]
    except (ValueError, KeyError):
        error = {"message": f"Réponse inattendue de l'API ({response.status_code}).", "details": None}
    if response.status_code == 401 and token:
        st.session_state.clear()
        st.session_state["notice"] = "Votre session a expiré. Reconnectez-vous."
        st.rerun()
    raise ApiError(error["message"], error["details"])


def get(path: str, **params):
    return call("GET", path, params=params)


def fetch(path: str, **params):
    """Lecture nécessaire à la page : en cas d'échec, affiche l'erreur et arrête la page."""
    try:
        return get(path, **params)
    except ApiError as exc:
        st.error(exc.message)
        if st.button("Réessayer"):
            st.rerun()
        st.stop()


def user() -> dict:
    return st.session_state["user"]


def can_operate() -> bool:
    return user()["role"] in ("analyste", "administrateur")
