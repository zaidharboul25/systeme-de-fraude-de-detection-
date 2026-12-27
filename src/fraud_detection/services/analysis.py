"""Analyse d'un lot : variables, modèles, score, alertes et mesure de dérive."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import func, insert, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fraud_detection.data.schema import COLUMNS
from fraud_detection.db.models import Alert, Analysis, Batch, Run, Transaction, User
from fraud_detection.features.build import build_features
from fraud_detection.models.bundle import LEVELS
from fraud_detection.models.drift import compute_drift
from fraud_detection.services import scoring
from fraud_detection.services.auth import audit
from fraud_detection.services.errors import Conflict, NotFound


def known_history(db: Session, batch_id: int | None, clients: set[str], until) -> pd.DataFrame:
    """Passé connu des clients du lot : référence livrée avec le modèle et lots déjà importés."""
    ref = scoring.reference_history()
    cols = ["id_transaction", "ts", "id_client", "montant"]
    query = select(Transaction.id_transaction, Transaction.ts, Transaction.id_client, Transaction.montant).where(
        Transaction.ts <= until
    )
    # Peu de clients : filtre en base. Un lot complet est filtré ensuite, pour éviter une requête démesurée.
    if len(clients) <= 500:
        query = query.where(Transaction.id_client.in_(clients))
    if batch_id is not None:
        query = query.where(Transaction.lot_id != batch_id)
    stored = pd.DataFrame(db.execute(query).all(), columns=cols)
    parts = [ref[ref["id_client"].isin(clients)]]
    if len(stored):
        stored["ts"] = pd.to_datetime(stored["ts"])
        parts.append(stored[stored["id_client"].isin(clients)])
    return pd.concat(parts, ignore_index=True).drop_duplicates("id_transaction")


def run_analysis(db: Session, batch_id: int, user: User) -> Run:
    if db.get(Batch, batch_id) is None:
        raise NotFound("Lot introuvable.")
    if db.scalar(select(Run.id).where(Run.lot_id == batch_id)):
        raise Conflict("Ce lot a déjà été analysé.")
    bundle, alpha, thresholds = scoring.active(db)

    fields = [getattr(Transaction, c) for c in COLUMNS]
    tx = pd.DataFrame(
        db.execute(select(Transaction.id, *fields).where(Transaction.lot_id == batch_id)).all(), columns=["pk", *COLUMNS]
    )
    tx["ts"] = pd.to_datetime(tx["ts"])
    history = known_history(db, batch_id, set(tx["id_client"]), tx["ts"].max().to_pydatetime())
    x = build_features(tx, scoring.reference_clients(), bundle.category_medians, history)
    scored = bundle.score(x, alpha, thresholds)
    flagged = scored.index[scored["niveau"] != "faible"]

    run = Run(
        lot_id=batch_id, utilisateur_id=user.id, nb_transactions=len(tx), nb_alertes=len(flagged),
        version_modele=bundle.version, configuration={"alpha": alpha, "seuils": thresholds, "poids_modeles": bundle.weights},
        derive=compute_drift(bundle.drift_profile, x),
    )  # fmt: skip
    db.add(run)
    try:
        db.flush()
    except IntegrityError as exc:  # deux analyses lancées simultanément
        db.rollback()
        raise Conflict("Ce lot a déjà été analysé.") from exc
    votes = pd.DataFrame(bundle.member_probabilities(x), index=x.index).round(6).to_dict("records")
    rows = scored.assign(journal_id=run.id, transaction_id=tx["pk"], modeles=votes).to_dict("records")
    db.execute(insert(Analysis), rows)
    if len(flagged):
        ids = dict(db.execute(select(Analysis.transaction_id, Analysis.id).where(Analysis.journal_id == run.id)).tuples().all())
        factors = bundle.explain(x.loc[flagged])
        db.execute(
            insert(Alert),
            [{"analyse_id": ids[int(tx.at[i, "pk"])], "facteurs": f} for i, f in zip(flagged, factors, strict=True)],
        )
    audit(db, user.id, "analyse", lot=batch_id, journal=run.id, alertes=len(flagged), version=bundle.version)
    db.commit()
    return run


def get_run(db: Session, run_id: int, limit: int, offset: int) -> dict:
    run = db.get(Run, run_id)
    if run is None:
        raise NotFound("Analyse introuvable.")
    counts = dict(
        db.execute(select(Analysis.niveau, func.count()).where(Analysis.journal_id == run_id).group_by(Analysis.niveau))
        .tuples()
        .all()
    )
    query = (
        select(Transaction.id_transaction, Analysis, Alert)
        .join(Analysis, Analysis.transaction_id == Transaction.id)
        .outerjoin(Alert, Alert.analyse_id == Analysis.id)
        .where(Analysis.journal_id == run_id)
        .order_by(Analysis.score_risque.desc(), Analysis.id)
        .limit(limit)
        .offset(offset)
    )
    return {
        "id": run.id, "lot_id": run.lot_id, "execute_le": run.execute_le, "statut": run.statut,
        "nb_transactions": run.nb_transactions, "nb_alertes": run.nb_alertes, "version_modele": run.version_modele,
        "configuration": run.configuration, "niveaux": {lvl: counts.get(lvl, 0) for lvl in LEVELS}, "derive": run.derive,
        "resultats": [
            {
                "id_transaction": ref, "probabilite_fraude": a.probabilite_fraude, "score_anomalie": a.score_anomalie,
                "modeles": a.modeles or {},
                "score_risque": a.score_risque, "niveau": a.niveau, "facteurs": alert.facteurs if alert else [],
                "alerte_id": alert.id if alert else None, "statut": alert.statut if alert else None,
                "version_modele": run.version_modele,
            }
            for ref, a, alert in db.execute(query)
        ],
    }  # fmt: skip
