"""Endpoints de l'API, préfixés par /api/v1."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response, UploadFile
from sqlalchemy import select

from fraud_detection.api import schemas as s
from fraud_detection.api.deps import Admin, AnyUser, Db, Operator, limiter
from fraud_detection.config import get_settings
from fraud_detection.db.models import AuditLog, Run, User
from fraud_detection.services import alerts, analysis, auth, dashboard, imports, pipeline, rag, scoring
from fraud_detection.services.errors import ServiceError

router = APIRouter(prefix="/api/v1")
Limit = Annotated[int, Query(ge=1, le=500)]
Offset = Annotated[int, Query(ge=0)]


class FileTooLarge(ServiceError):
    status, code = 413, "fichier_trop_volumineux"


# --- Authentification et comptes ------------------------------------------------
@router.post("/auth/login", tags=["Authentification"], summary="Ouvrir une session")
def login(body: s.LoginIn, request: Request, db: Db) -> dict:
    limit = get_settings().login_limit_per_minute
    limiter.check(f"login-email:{body.email.lower()}", limit)
    limiter.check(f"login-ip:{request.client.host if request.client else '-'}", limit * 5)
    token, user = auth.login(db, body.email, body.mot_de_passe)
    return {"access_token": token, "token_type": "bearer", "utilisateur": s.UserOut.model_validate(user).model_dump()}


@router.get("/auth/me", tags=["Authentification"], response_model=s.UserOut)
def me(user: AnyUser):
    return user


@router.get("/users", tags=["Utilisateurs"], response_model=list[s.UserOut])
def users(db: Db, _: Admin):
    return db.scalars(select(User).order_by(User.id)).all()


@router.get("/users/assignables", tags=["Utilisateurs"], summary="Comptes pouvant recevoir une alerte")
def assignable(db: Db, _: AnyUser) -> list[dict]:
    query = select(User.id, User.nom).where(User.actif, User.role != "superviseur").order_by(User.nom)
    return [{"id": i, "nom": n} for i, n in db.execute(query)]


@router.post("/users", tags=["Utilisateurs"], response_model=s.UserOut, status_code=201)
def create_user(body: s.UserCreate, db: Db, admin: Admin):
    return auth.create_user(db, body.nom, body.email, body.mot_de_passe, body.role, admin.id)


@router.patch("/users/{user_id}", tags=["Utilisateurs"], response_model=s.UserOut)
def update_user(user_id: int, body: s.UserPatch, db: Db, admin: Admin):
    return auth.update_user(db, user_id, body.model_dump(exclude_none=True), admin)


@router.get("/audit", tags=["Utilisateurs"], summary="Journal d'audit")
def audit_log(db: Db, _: Admin, limit: Limit = 100, offset: Offset = 0) -> list[dict]:
    query = (
        select(AuditLog, User.nom).outerjoin(User, User.id == AuditLog.utilisateur_id)
        .order_by(AuditLog.id.desc()).limit(limit).offset(offset)
    )  # fmt: skip
    return [{"date": a.date, "auteur": nom, "action": a.action, "detail": a.detail} for a, nom in db.execute(query)]


# --- Import et analyse ----------------------------------------------------------
@router.post("/transactions/import", tags=["Transactions"], status_code=201, summary="Importer et valider un fichier")
def import_transactions(file: UploadFile, db: Db, user: Operator) -> dict:
    limit = get_settings().max_upload_mb * 1024 * 1024
    content = file.file.read(limit + 1)
    if len(content) > limit:
        raise FileTooLarge(f"Le fichier dépasse {get_settings().max_upload_mb} Mo.")
    batch = imports.import_file(db, content, file.filename or "", user)
    return {"lot_id": batch.id, "fichier": batch.fichier, "nb_transactions": batch.nb_transactions, "rapport": batch.rapport}


@router.get("/transactions/batches", tags=["Transactions"], summary="Historique des lots importés")
def batches(db: Db, _: AnyUser, limit: Limit = 50, offset: Offset = 0) -> list[dict]:
    return imports.list_batches(db, limit, offset)


@router.post("/analysis/run", tags=["Analyse"], status_code=201, summary="Analyser un lot")
def run_analysis(body: s.RunIn, db: Db, user: Operator) -> dict:
    run = analysis.run_analysis(db, body.lot_id, user)
    return analysis.get_run(db, run.id, 20, 0)


@router.get("/analysis/{analysis_id}", tags=["Analyse"], summary="Consulter les résultats")
def get_analysis(analysis_id: int, db: Db, _: AnyUser, limit: Limit = 100, offset: Offset = 0) -> dict:
    return analysis.get_run(db, analysis_id, limit, offset)


# --- Alertes --------------------------------------------------------------------
def alert_filters(
    niveau: Annotated[list[s.Niveau] | None, Query()] = None,
    statut: Annotated[list[s.Statut] | None, Query()] = None,
    categorie: Annotated[list[str] | None, Query(max_length=20)] = None,
    canal: Annotated[list[str] | None, Query(max_length=20)] = None,
    pays: Annotated[list[str] | None, Query(max_length=50)] = None,
    lot_id: int | None = None,
    date_debut: date | None = None,
    date_fin: date | None = None,
    montant_min: Annotated[float | None, Query(ge=0)] = None,
    montant_max: Annotated[float | None, Query(ge=0)] = None,
    assigne_a: int | None = None,
    recherche: Annotated[str | None, Query(max_length=64)] = None,
) -> dict:
    return dict(locals())


Filters = Annotated[dict, Depends(alert_filters)]


@router.get("/alerts", tags=["Alertes"], summary="Lister les alertes, avec filtres, tri et pagination")
def list_alerts(
    db: Db,
    user: AnyUser,
    filters: Filters,
    tri: Literal["score", "date", "montant", "probabilite", "anomalie"] = "score",
    ordre: Literal["asc", "desc"] = "desc",
    limit: Limit = 50,
    offset: Offset = 0,
) -> dict:
    return alerts.list_alerts(db, filters, tri, ordre == "desc", limit, offset, user)


@router.get("/alerts/export", tags=["Alertes"], summary="Exporter les alertes filtrées en CSV")
def export_alerts(db: Db, user: AnyUser, filters: Filters) -> Response:
    return Response(
        alerts.export_csv(db, filters, user),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="alertes.csv"'},
    )


@router.get("/alerts/{alert_id}", tags=["Alertes"])
def get_alert(alert_id: int, db: Db, user: AnyUser) -> dict:
    return alerts.get_alert(db, alert_id, user)


@router.patch("/alerts/{alert_id}", tags=["Alertes"], summary="Modifier statut, assignation ou commentaire")
def patch_alert(alert_id: int, body: s.AlertPatch, db: Db, user: Operator) -> dict:
    return alerts.update_alert(db, alert_id, body.model_dump(exclude_unset=True), user)


# --- Tableau de bord, modèles et assistant ---------------------------------------
@router.get("/dashboard/summary", tags=["Tableau de bord"])
def summary(db: Db, _: AnyUser, date_debut: date | None = None, date_fin: date | None = None, lot_id: int | None = None) -> dict:
    return dashboard.summary(db, date_debut, date_fin, lot_id)


@router.get("/models/metrics", tags=["Modèles"], summary="Métriques, configuration active et versions")
def model_metrics(db: Db, _: AnyUser) -> dict:
    return {
        "actif": scoring.describe(db),
        "evaluation": scoring.read_report("evaluation.json"),
        "comparaison": scoring.read_report("comparaison.json"),
        "entrainement": scoring.read_report("entrainement.json"),
        "versions": scoring.list_versions(),
    }


@router.get("/models/drift", tags=["Modèles"], summary="Dérive des variables par lot analysé")
def drift(db: Db, _: AnyUser) -> list[dict]:
    runs = db.scalars(select(Run).order_by(Run.id.desc()).limit(20))
    return [{"analyse_id": r.id, "lot_id": r.lot_id, "execute_le": r.execute_le, "variables": r.derive} for r in runs]


@router.patch("/models/config", tags=["Modèles"], summary="Choisir la version, la pondération et les seuils")
def configure_model(body: s.ConfigPatch, db: Db, admin: Admin) -> dict:
    return scoring.update_config(db, body.model_dump(exclude_unset=True), admin)


@router.get("/pipeline", tags=["Pipeline"], summary="État réel des étapes, de la donnée brute à la décision")
def pipeline_overview(db: Db, _: AnyUser) -> dict:
    return pipeline.overview(db)


@router.get("/pipeline/examples", tags=["Pipeline"], summary="Transactions importées à rejouer")
def pipeline_examples(db: Db, _: Operator) -> list[dict]:
    return pipeline.examples(db)


@router.post("/pipeline/trace", tags=["Pipeline"], summary="Exécuter le pipeline sur une transaction, étape par étape")
def pipeline_trace(body: s.TraceIn, db: Db, _: Operator) -> dict:
    return pipeline.trace(db, body.model_dump())


@router.post("/assistant/query", tags=["Assistant"], summary="Interroger la documentation interne")
def ask(body: s.QuestionIn, db: Db, user: Operator) -> dict:
    alert = alerts.get_alert(db, body.alerte_id, user) if body.alerte_id else None
    return rag.answer(body.question, alert)
