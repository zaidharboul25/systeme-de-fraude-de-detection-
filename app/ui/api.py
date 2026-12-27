"""Small authenticated client for the local FastAPI service."""

from __future__ import annotations

import os

import httpx

BASE_URL = os.getenv("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def request(method: str, path: str, token: str | None = None, **kwargs):
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = httpx.request(method, f"{BASE_URL}{path}", headers=headers, timeout=45, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(f"API indisponible à {BASE_URL}. Démarrez l’API puis réessayez.") from exc
    if response.status_code >= 400:
        try:
            message = response.json().get("error", {}).get("message", response.text)
        except (ValueError, AttributeError):
            message = response.text or f"Erreur HTTP {response.status_code}"
        if response.status_code == 401:
            message = "Session expirée. Reconnectez-vous."
        raise ApiError(message, response.status_code)
    if "text/csv" in response.headers.get("content-type", ""):
        return response.content
    return response.json() if response.content else None


def get(path: str, token: str, **params):
    return request("GET", path, token, params={k: v for k, v in params.items() if v not in (None, "", [])})


def post(path: str, token: str, **kwargs):
    return request("POST", path, token, **kwargs)


def patch(path: str, token: str, **kwargs):
    return request("PATCH", path, token, **kwargs)
