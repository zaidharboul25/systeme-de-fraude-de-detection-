"""Consultation, traitement et export des alertes."""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, time, timedelta

from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session

from fraud_detection.db.models import TRANSITIONS, Alert, AlertEvent, Analysis, Run, Transaction, User, now
from fraud_detection.services.auth import audit
from fraud_detection.services.errors import Forbidden, NotFound, ServiceError

SORTS = {
    "score": Analysis.score_risque,
    "date": Transaction.ts,
    "montant": Transaction.montant,
    "probabilite": Analysis.probabilite_fraude,
    "anomalie": Analysis.score_anomalie,
}
EXPORT_LIMIT = 50_000


def _base() -> Select:
    return (
        select(Alert, Analysis, Transaction, Run.version_modele, User.nom)
        .join(Analysis, Alert.analyse_id == Analysis.id)
        .join(Transaction, Analysis.transaction_id == Transaction.id)
        .join(Run, Analysis.journal_id == Run.id)
        .outerjoin(User, Alert.assigne_a == User.id)
    )


def mask(value: str) -> str:
    return value[:2] + "•" * max(len(value) - 4, 3) + value[-2:]


def _row(row, hide_client: bool) -> dict:
    alert, analysis, tx, version, assignee = row
    return {
        "id": alert.id, "statut": alert.statut, "niveau": analysis.niveau, "score_risque": round(analysis.score_risque, 1),
        "probabilite_fraude": round(analysis.probabilite_fraude, 4), "score_anomalie": round(analysis.score_anomalie, 4),
        "id_transaction": tx.id_transaction, "ts": tx.ts, "montant": tx.montant, "categorie": tx.categorie,
        "canal": tx.canal, "ville": tx.ville, "pays": tx.pays,
        "id_client": mask(tx.id_client) if hide_client else tx.id_client,
        "assigne_a": alert.assigne_a, "assigne_nom": assignee, "commentaire": alert.commentaire,
        "modifiee_le": alert.modifiee_le, "version_modele": version,
    }  # fmt: skip


def _filtered(filters: dict) -> Select:
    query = _base()
    for key, column in (
        ("niveau", Analysis.niveau), ("statut", Alert.statut), ("categorie", Transaction.categorie),
        ("canal", Transaction.canal), ("pays", Transaction.pays),
    ):  # fmt: skip
        if filters.get(key):
            query = query.where(column.in_(filters[key]))
    if filters.get("lot_id"):
        query = query.where(Transaction.lot_id == filters["lot_id"])
    if filters.get("montant_min") is not None:
        query = query.where(Transaction.montant >= filters["montant_min"])
    if filters.get("montant_max") is not None:
        query = query.where(Transaction.montant <= filters["montant_max"])
    start: date | None = filters.get("date_debut")
    end: date | None = filters.get("date_fin")
    if start:
        query = query.where(Transaction.ts >= datetime.combine(start, time.min))
    if end:
        query = query.where(Transaction.ts < datetime.combine(end + timedelta(days=1), time.min))
    if filters.get("assigne_a"):
        query = query.where(Alert.assigne_a == filters["assigne_a"])
    if filters.get("recherche"):
        term = filters["recherche"].strip()
        query = query.where(
            or_(Transaction.id_transaction.contains(term, autoescape=True), Transaction.id_client == term.upper())
        )
    return query


def list_alerts(db: Session, filters: dict, sort: str, desc: bool, limit: int, offset: int, user: User) -> dict:
    query = _filtered(filters)
    total = db.scalar(select(func.count()).select_from(query.with_only_columns(Alert.id).subquery()))
    column = SORTS[sort]
    query = query.order_by(column.desc() if desc else column.asc(), Alert.id).limit(limit).offset(offset)
    hide = user.role == "superviseur"
    return {"total": total, "limit": limit, "offset": offset, "alertes": [_row(r, hide) for r in db.execute(query)]}


def _get(db: Session, alert_id: int):
    row = db.execute(_base().where(Alert.id == alert_id)).first()
    if row is None:
        raise NotFound("Alerte introuvable.")
    return row


def explain_decision(
    probabilite_fraude: float,
    score_anomalie: float,
    score_risque: float,
    configuration: dict | None,
) -> dict:
    """Décompose le score final entre fraude supervisée et anomalie à partir des valeurs enregistrées."""
    cfg = configuration or {}
    alpha = cfg.get("alpha")
    seuils = cfg.get("seuils") or {}
    seuil_moyen = seuils.get("moyen")
    bounds = cfg.get("bornes_anomalie")

    if alpha is None:
        return {
            "alpha": None,
            "beta": None,
            "seuil_moyen": seuil_moyen,
            "contribution_fraude": None,
            "contribution_anomalie": None,
            "part_anomalie": None,
            "score_sans_anomalie": None,
            "alerte_sans_anomalie": None,
            "declenchee_par_anomalie": None,
            "bornes_anomalie": list(bounds) if bounds else None,
            "score_anomalie_brut_estime": None,
            "resume": "Pondération alpha/beta non enregistrée pour cette analyse.",
            "type_explication": "regle_calcul",
        }

    alpha = float(alpha)
    beta = round(1.0 - alpha, 4)
    fraud_pts = 100.0 * alpha * float(probabilite_fraude)
    anom_pts = 100.0 * (1.0 - alpha) * float(score_anomalie)
    anom_share = anom_pts / score_risque if score_risque > 0 else 0.0

    raw_est = None
    if bounds and len(bounds) == 2 and 0.0 < float(score_anomalie) < 1.0:
        low, high = float(bounds[0]), float(bounds[1])
        raw_est = round(low + float(score_anomalie) * (high - low), 4)

    alerte_sans_anomalie = None
    declenchee_par_anomalie = None
    if seuil_moyen is not None:
        seuil_moyen = float(seuil_moyen)
        alerte_sans_anomalie = fraud_pts >= seuil_moyen
        declenchee_par_anomalie = (score_risque >= seuil_moyen) and (fraud_pts < seuil_moyen)
        if declenchee_par_anomalie:
            resume = (
                f"Alerte déclenchée grâce à la composante d'anomalie : la contribution fraude "
                f"({fraud_pts:.1f} pts) est sous le seuil moyen ({seuil_moyen:.1f}), mais l'anomalie "
                f"ajoute {anom_pts:.1f} pts (score final {score_risque:.1f})."
            )
        elif alerte_sans_anomalie:
            resume = (
                f"Alerte maintenue sans la composante d'anomalie : la contribution fraude seule "
                f"({fraud_pts:.1f} pts) atteint le seuil moyen ({seuil_moyen:.1f}), et l'anomalie "
                f"ajoute {anom_pts:.1f} pts (score final {score_risque:.1f})."
            )
        else:
            resume = (
                f"Contribution fraude : {fraud_pts:.1f} pts ; contribution anomalie : {anom_pts:.1f} pts "
                f"(score final {score_risque:.1f}, seuil moyen {seuil_moyen:.1f})."
            )
    else:
        resume = (
            f"Contribution fraude : {fraud_pts:.1f} pts ; contribution anomalie : {anom_pts:.1f} pts "
            f"(score final {score_risque:.1f})."
        )

    return {
        "alpha": alpha,
        "beta": beta,
        "seuil_moyen": seuil_moyen,
        "contribution_fraude": round(fraud_pts, 2),
        "contribution_anomalie": round(anom_pts, 2),
        "part_anomalie": round(anom_share, 4),
        "score_sans_anomalie": round(fraud_pts, 2),
        "alerte_sans_anomalie": alerte_sans_anomalie,
        "declenchee_par_anomalie": declenchee_par_anomalie,
        "bornes_anomalie": [float(b) for b in bounds] if bounds else None,
        "score_anomalie_brut_estime": raw_est,
        "resume": resume,
        "type_explication": "regle_calcul",
    }


def get_alert(db: Session, alert_id: int, user: User) -> dict:
    row = _get(db, alert_id)
    alert, scores, tx, *_ = row
    configuration = dict(db.scalar(select(Run.configuration).where(Run.id == scores.journal_id)) or {})
    if "bornes_anomalie" not in configuration:
        try:
            from fraud_detection.services import scoring

            active_bundle, _, _ = scoring.active(db)
            if active_bundle.version == row[3]:
                configuration["bornes_anomalie"] = [float(b) for b in active_bundle.anomaly_bounds]
        except Exception:
            pass
    hide = user.role == "superviseur"
    events = db.execute(
        select(AlertEvent, User.nom).join(User, User.id == AlertEvent.utilisateur_id)
        .where(AlertEvent.alerte_id == alert_id).order_by(AlertEvent.id.desc())
    )  # fmt: skip
    context = db.execute(
        select(Transaction, Analysis.score_risque, Analysis.niveau)
        .outerjoin(Analysis, Analysis.transaction_id == Transaction.id)
        .where(Transaction.id_client == tx.id_client, Transaction.ts <= tx.ts, Transaction.id != tx.id)
        .order_by(Transaction.ts.desc(), Transaction.id.desc()).limit(8)
    )  # fmt: skip
    allowed = TRANSITIONS[alert.statut]
    if user.role == "superviseur" or (alert.statut == "resolue" and user.role != "administrateur"):
        allowed = set()
    return _row(row, hide) | {
        "id_commercant": tx.id_commercant, "type_carte": tx.type_carte, "facteurs": alert.facteurs,
        "modeles": scores.modeles or {}, "poids_modeles": configuration.get("poids_modeles", {}),
        "explication_decision": explain_decision(
            scores.probabilite_fraude, scores.score_anomalie, scores.score_risque, configuration
        ),
        "transitions": sorted(allowed),
        "historique": [
            {"date": e.date, "auteur": nom, "ancien_statut": e.ancien_statut, "nouveau_statut": e.nouveau_statut,
             "commentaire": e.commentaire} for e, nom in events
        ],
        "operations_client": [
            {"ts": t.ts, "montant": t.montant, "categorie": t.categorie, "canal": t.canal, "ville": t.ville, "pays": t.pays,
             "score_risque": s, "niveau": n} for t, s, n in context
        ],
    }  # fmt: skip


def update_alert(db: Session, alert_id: int, changes: dict, user: User) -> dict:
    """Décision humaine : statut, commentaire ou assignation, toujours historisés."""
    alert = _get(db, alert_id)[0]
    old, new = alert.statut, changes.get("statut") or alert.statut
    comment = (changes.get("commentaire") or "").strip()
    if new != old:
        if new not in TRANSITIONS[old]:
            raise ServiceError(f"Transition impossible de « {old} » vers « {new} ».")
        if old == "resolue" and user.role != "administrateur":
            raise Forbidden("Seul un administrateur peut rouvrir une alerte résolue.")
        if new in ("confirmee", "ecartee") and not comment:
            raise ServiceError("Un commentaire est requis pour confirmer ou écarter une alerte.")
        alert.statut = new
    if "assigne_a" in changes:
        target = changes["assigne_a"]
        assignee = db.get(User, target) if target is not None else None
        if target is not None and (assignee is None or not assignee.actif or assignee.role == "superviseur"):
            raise ServiceError("L'alerte ne peut être assignée qu'à un analyste ou un administrateur actif.")
        alert.assigne_a = target
    if comment:
        alert.commentaire = comment
    if new != old or comment:
        db.add(AlertEvent(alerte_id=alert.id, utilisateur_id=user.id, ancien_statut=old, nouveau_statut=new, commentaire=comment))
    alert.modifiee_le = now()
    audit(db, user.id, "traitement_alerte", alerte=alert.id, de=old, vers=new)
    db.commit()
    return get_alert(db, alert_id, user)


def _safe_cell(value):
    """Neutralise les formules à l'ouverture dans un tableur."""
    return "'" + value if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def export_csv(db: Session, filters: dict, user: User) -> str:
    query = _filtered(filters).order_by(Analysis.score_risque.desc(), Alert.id).limit(EXPORT_LIMIT)
    rows = [_row(r, user.role == "superviseur") for r in db.execute(query)]
    buffer = io.StringIO()
    columns = [
        "id", "id_transaction", "ts", "id_client", "montant", "categorie", "canal", "ville", "pays", "niveau", "score_risque",
        "probabilite_fraude", "score_anomalie", "statut", "assigne_nom", "commentaire", "version_modele",
    ]  # fmt: skip
    writer = csv.DictWriter(buffer, columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: _safe_cell(v) for k, v in row.items()} for row in rows)
    audit(db, user.id, "export", lignes=len(rows))
    db.commit()
    return "\ufeff" + buffer.getvalue()  # BOM : accents corrects dans Excel
