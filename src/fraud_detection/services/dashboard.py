"""Indicateurs du tableau de bord, agrégés en base."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from fraud_detection.db.models import STATUTS, Alert, Analysis, Batch, Run, Transaction
from fraud_detection.models.bundle import LEVELS


def summary(db: Session, start: date | None = None, end: date | None = None, batch_id: int | None = None) -> dict:
    conditions = []
    if start:
        conditions.append(Transaction.ts >= datetime.combine(start, time.min))
    if end:
        conditions.append(Transaction.ts < datetime.combine(end + timedelta(days=1), time.min))
    if batch_id:
        conditions.append(Transaction.lot_id == batch_id)

    flagged = case((Alert.id.is_not(None), 1), else_=0)
    flagged_amount = case((Alert.id.is_not(None), Transaction.montant), else_=0)

    def query(*columns):
        return (
            select(*columns).select_from(Transaction)
            .join(Analysis, Analysis.transaction_id == Transaction.id)
            .outerjoin(Alert, Alert.analyse_id == Analysis.id)
            .where(*conditions)
        )  # fmt: skip

    n, amount, n_alerts, risk_amount, first, last = db.execute(
        query(
            func.count(), func.coalesce(func.sum(Transaction.montant), 0), func.coalesce(func.sum(flagged), 0),
            func.coalesce(func.sum(flagged_amount), 0), func.min(Transaction.ts), func.max(Transaction.ts),
        )
    ).one()  # fmt: skip
    status = dict(
        db.execute(query(Alert.statut, func.count()).where(Alert.id.is_not(None)).group_by(Alert.statut)).tuples().all()
    )
    levels = dict(db.execute(query(Analysis.niveau, func.count()).group_by(Analysis.niveau)).tuples().all())
    cross = db.execute(
        query(Analysis.niveau, Alert.statut, func.count()).where(Alert.id.is_not(None)).group_by(Analysis.niveau, Alert.statut)
    )

    day = func.date(Transaction.ts)
    series = [
        {"jour": str(d), "transactions": t, "alertes": int(a), "critiques": int(c)}
        for d, t, a, c in db.execute(
            query(day, func.count(), func.sum(flagged), func.sum(case((Analysis.niveau == "critique", 1), else_=0)))
            .group_by(day).order_by(day)
        )
    ]  # fmt: skip

    def breakdown(column) -> list[dict]:
        rows = db.execute(
            query(column, func.count(), func.sum(flagged), func.sum(flagged_amount))
            .group_by(column).order_by(func.sum(flagged).desc()).limit(12)
        )  # fmt: skip
        return [
            {
                "valeur": v,
                "transactions": t,
                "alertes": int(a),
                "taux": round(a / t, 4),
                "montant_signale": round(float(m), 2),
            }
            for v, t, a, m in rows
        ]

    bucket = case(*[(Analysis.score_risque < 10 * (i + 1), i) for i in range(9)], else_=9)
    hist = dict(db.execute(query(bucket, func.count()).group_by(bucket)).tuples().all())

    decided = status.get("confirmee", 0) + status.get("ecartee", 0)
    return {
        "transactions_analysees": n,
        "montant_total": round(float(amount), 2),
        "alertes": int(n_alerts),
        "taux_signalement": round(n_alerts / n, 5) if n else 0,
        "montant_signale": round(float(risk_amount), 2),
        "periode": [first, last],
        "par_statut": {s: status.get(s, 0) for s in STATUTS},
        "par_niveau": {lvl: levels.get(lvl, 0) for lvl in LEVELS},
        "niveau_statut": [{"niveau": a, "statut": b, "n": c} for a, b, c in cross],
        "taux_confirmation": round(status.get("confirmee", 0) / decided, 4) if decided else None,
        "serie": series,
        "par_categorie": breakdown(Transaction.categorie),
        "par_canal": breakdown(Transaction.canal),
        "par_pays": breakdown(Transaction.pays),
        "distribution_scores": [{"tranche": f"{10 * i} à {10 * i + 10}", "n": hist.get(i, 0)} for i in range(10)],
        "lots_en_attente": db.scalar(select(func.count()).select_from(Batch).outerjoin(Run).where(Run.id.is_(None))),
    }
