"""Configuration : chemins, paramètres du pipeline et variables d'environnement."""

from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(os.environ.get("FRAUD_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SAMPLES = ROOT / "data" / "samples"
SYNTHETIC = ROOT / "data" / "synthetic"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
VAR = ROOT / "var"

EXPERIMENT = "detection-fraudes"
REGISTERED_MODEL = "fraud-detector"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    app_env: str = "development"
    database_url: str = f"sqlite:///{(VAR / 'fraud.db').as_posix()}"
    jwt_secret: str = ""
    jwt_ttl_minutes: int = 480
    mlflow_tracking_uri: str = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

    max_upload_mb: int = 20
    max_rows: int = 100_000
    rate_limit_per_minute: int = 300
    login_limit_per_minute: int = 8

    # Assistant : synthèse extractive locale par défaut, LLM local Ollama si renseigné.
    ollama_url: str = ""
    ollama_model: str = "llama3.2"

    demo_admin_password: str = ""
    demo_analyste_password: str = ""
    demo_superviseur_password: str = ""

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    def signing_key(self) -> str:
        """Clé JWT : obligatoire en production, générée et conservée localement en développement."""
        if self.jwt_secret:
            if len(self.jwt_secret) < 32:
                raise RuntimeError("JWT_SECRET doit contenir au moins 32 caractères.")
            return self.jwt_secret
        if self.is_production:
            raise RuntimeError("JWT_SECRET est obligatoire en production.")
        path = VAR / "jwt.secret"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
        return path.read_text(encoding="utf-8").strip()


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
