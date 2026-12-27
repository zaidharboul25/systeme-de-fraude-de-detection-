"""Application FastAPI : `uvicorn fraud_detection.api.main:app`."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from starlette.exceptions import HTTPException

from fraud_detection import __version__
from fraud_detection.api.deps import Db
from fraud_detection.api.routes import router
from fraud_detection.config import get_settings
from fraud_detection.db.session import init_db, new_session
from fraud_detection.services import scoring
from fraud_detection.services.errors import ServiceError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("fraud_detection.api")

_model_state: dict = {"ready": False, "version": None, "error": None}


def preload() -> None:
    try:
        with new_session() as db:
            bundle, _, _ = scoring.active(db)
        scoring.reference_clients(), scoring.reference_history()
        if getattr(bundle, "reference_row", None):
            bundle.score(pd.DataFrame([bundle.reference_row]))
        _model_state.update(ready=True, version=bundle.version, error=None)
        log.info("Modèle %s chargé", bundle.version)
    except Exception as exc:  # l'API doit démarrer même sans modèle ; la page concernée l'expliquera
        _model_state.update(ready=False, version=None, error=type(exc).__name__)
        log.warning("Préchargement du modèle impossible : %s", type(exc).__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_settings().signing_key()  # échoue au démarrage si le secret manque en production
    init_db()
    # Le chargement de TensorFlow et des modèles prend environ dix secondes : il se fait avant la première demande.
    threading.Thread(target=preload, daemon=True).start()
    yield


app = FastAPI(
    title="Détection intelligente des fraudes",
    version=__version__,
    description="Les scores aident à prioriser l'examen. Ils ne constituent pas une preuve de fraude.",
    lifespan=lifespan,
)
app.include_router(router)


def error(status: int, code: str, message: str, details=None) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    body = {"error": {"code": code, "message": message, "details": jsonable_encoder(details)}}
    return JSONResponse(body, status_code=status, headers=headers)


@app.exception_handler(ServiceError)
async def on_service_error(_: Request, exc: ServiceError):
    return error(exc.status, exc.code, exc.message, exc.details)


@app.exception_handler(RequestValidationError)
async def on_validation_error(_: Request, exc: RequestValidationError):
    # Les valeurs reçues ne sont pas renvoyées : elles peuvent contenir un mot de passe.
    details = [{"champ": ".".join(map(str, e["loc"][1:])), "erreur": e["msg"]} for e in exc.errors()]
    return error(422, "validation", "Certains champs sont invalides.", details)


@app.exception_handler(HTTPException)
async def on_http_error(_: Request, exc: HTTPException):
    return error(exc.status_code, "http", str(exc.detail))


@app.exception_handler(Exception)
async def on_unexpected(request: Request, exc: Exception):
    log.error("Erreur inattendue sur %s %s", request.method, request.url.path, exc_info=exc)
    return error(500, "erreur_interne", "Une erreur interne est survenue.")


@app.get("/health", tags=["Supervision"])
def health(db: Db) -> dict:
    db.execute(text("SELECT 1"))
    return {"statut": "ok", "version": __version__}


@app.get("/ready", tags=["Supervision"])
def ready(db: Db) -> JSONResponse:
    """Sonde de disponibilité : vérifie la base ET le chargement effectif du modèle."""
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    model_ok = bool(_model_state["ready"])
    payload = {
        "statut": "pret" if (db_ok and model_ok) else "indisponible",
        "version": __version__,
        "db": "ok" if db_ok else "erreur",
        "modele": "charge" if model_ok else "non_charge",
        "version_modele": _model_state["version"],
    }
    if not model_ok and _model_state["error"]:
        payload["detail"] = _model_state["error"]
    return JSONResponse(payload, status_code=200 if (db_ok and model_ok) else 503)
