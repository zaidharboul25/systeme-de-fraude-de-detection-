"""Chargement des versions de modèle et configuration active."""

from __future__ import annotations

import json
import logging
from functools import lru_cache

import joblib
import pandas as pd
from sqlalchemy.orm import Session

from fraud_detection.config import MODELS, PROCESSED, REGISTERED_MODEL, REPORTS
from fraud_detection.db.models import ModelConfig, User
from fraud_detection.models.bundle import FraudBundle
from fraud_detection.services.auth import audit
from fraud_detection.services.errors import NotFound, ServiceError, Unavailable

log = logging.getLogger(__name__)


def _local_path():
    """Champion désigné par le pipeline, sinon dernier modèle entraîné."""
    champion = MODELS / "champion.joblib"
    return champion if champion.exists() else MODELS / "bundle.joblib"


@lru_cache(maxsize=4)
def _load_local(_mtime: float) -> FraudBundle:
    return joblib.load(_local_path())


@lru_cache(maxsize=4)
def _load_registered(number: int) -> FraudBundle:
    import mlflow

    from fraud_detection.pipeline import tracking

    tracking.setup()
    return mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}/{number}").unwrap_python_model().bundle


def load_bundle(number: int | None) -> FraudBundle:
    if number is not None:
        try:
            return _load_registered(number)
        except Exception as exc:
            log.exception("Chargement de la version %s impossible", number)
            raise Unavailable("Cette version du modèle n'a pas pu être chargée depuis MLflow.") from exc
    path = _local_path()
    if not path.exists():
        raise Unavailable("Aucun modèle disponible. Lancez « dvc repro » ou « dvc pull ».")
    return _load_local(path.stat().st_mtime)


@lru_cache
def reference_clients() -> pd.DataFrame:
    paths = [PROCESSED / "clients.parquet", PROCESSED / "clients_generes.parquet"]
    return pd.concat([pd.read_parquet(p) for p in paths if p.exists()], ignore_index=True)


@lru_cache
def reference_history() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "historique.parquet")


def get_config(db: Session) -> ModelConfig:
    config = db.get(ModelConfig, 1)
    if config is None:
        config = ModelConfig(id=1)
        db.add(config)
        db.flush()
    return config


def active(db: Session) -> tuple[FraudBundle, float, dict]:
    """Modèle actif, alpha et seuils effectifs."""
    config = get_config(db)
    bundle = load_bundle(config.numero_registre)
    return bundle, bundle.alpha if config.alpha is None else config.alpha, config.seuils or bundle.thresholds


def describe(db: Session) -> dict:
    config = get_config(db)
    bundle, alpha, thresholds = active(db)
    return {
        "numero_registre": config.numero_registre,
        "version": bundle.version,
        "modele": bundle.model_name,
        "poids_modeles": bundle.weights,
        "alpha": alpha,
        "beta": round(1 - alpha, 4),
        "seuils": thresholds,
        "recommandation": {"alpha": bundle.alpha, "seuils": bundle.thresholds},
        "personnalisee": config.alpha is not None or config.seuils is not None,
    }


def update_config(db: Session, changes: dict, user: User) -> dict:
    """Change de version, de pondération ou de seuils. Ne s'applique qu'aux analyses suivantes."""
    config = get_config(db)
    if changes.pop("reinitialiser", False):
        config.alpha = config.seuils = None
    if "numero_registre" in changes and changes["numero_registre"] != config.numero_registre:
        number = changes["numero_registre"]
        if number is not None and number not in {v["numero"] for v in list_versions()}:
            raise NotFound("Cette version n'existe pas dans le registre MLflow.")
        load_bundle(number)  # échoue avant d'enregistrer si l'artefact est inutilisable
        config.numero_registre = number
        config.alpha = config.seuils = None  # les seuils calibrés appartiennent à chaque version
    if changes.get("alpha") is not None:
        config.alpha = changes["alpha"]
    if changes.get("seuils") is not None:
        s = changes["seuils"]
        if not 0 < s["moyen"] < s["eleve"] < s["critique"] <= 100:
            raise ServiceError("Les seuils doivent être croissants : moyen < élevé < critique.")
        config.seuils = dict(s)
    audit(
        db, user.id, "configuration_modele",
        numero_registre=config.numero_registre, alpha=config.alpha, seuils=config.seuils,
    )  # fmt: skip
    db.commit()
    return describe(db)


def list_versions() -> list[dict]:
    """Versions du registre MLflow ; liste vide si le serveur de suivi est injoignable."""
    try:
        from mlflow import MlflowClient

        from fraud_detection.pipeline import tracking

        tracking.setup()
        client = MlflowClient()
        aliases: dict[str, list[str]] = {}
        for alias, number in client.get_registered_model(REGISTERED_MODEL).aliases.items():
            aliases.setdefault(str(number), []).append(alias)
        out = []
        for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'"):
            metrics = client.get_run(v.run_id).data.metrics if v.run_id else {}
            out.append(
                {
                    "numero": int(v.version),
                    "version": v.tags.get("version", ""),
                    "alias": sorted(aliases.get(str(v.version), [])),
                    "cree_le": pd.Timestamp(v.creation_timestamp, unit="ms").to_pydatetime(),
                    "metriques": {k[5:]: round(m, 4) for k, m in metrics.items() if k.startswith("test_")},
                }
            )
        return sorted(out, key=lambda d: -d["numero"])
    except Exception as exc:
        log.warning("Registre MLflow vide ou injoignable : %s", str(exc)[:200])
        return []


def read_report(name: str) -> dict:
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
