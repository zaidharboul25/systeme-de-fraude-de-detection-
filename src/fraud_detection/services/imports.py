"""Import d'un fichier : validation, dédoublonnage et enregistrement du lot."""

from __future__ import annotations

import hashlib
from pathlib import PurePath

import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session

from fraud_detection.config import get_settings
from fraud_detection.data.schema import COLUMNS, InvalidFile, read_file, validate
from fraud_detection.db.models import Batch, Run, Transaction, User
from fraud_detection.services.auth import audit
from fraud_detection.services.errors import ServiceError


class UnprocessableFile(ServiceError):
    status, code = 422, "fichier_invalide"


def _existing_ids(db: Session, ids: list[str]) -> set[str]:
    found: set[str] = set()
    for i in range(0, len(ids), 900):
        found.update(db.scalars(select(Transaction.id_transaction).where(Transaction.id_transaction.in_(ids[i : i + 900]))))
    return found


def import_file(db: Session, content: bytes, filename: str, user: User) -> Batch:
    try:
        raw, malformed = read_file(content, filename, get_settings().max_rows)
        clean, report = validate(raw, malformed)
    except InvalidFile as exc:
        raise UnprocessableFile(str(exc)) from exc

    known = _existing_ids(db, clean["id_transaction"].tolist())
    if known:
        clean = clean[~clean["id_transaction"].isin(known)]
        report.rejets["deja_importee"] = len(known)
        report.lignes_valides = len(clean)
    if clean.empty:
        raise UnprocessableFile("Aucune transaction exploitable dans ce fichier.", report.as_dict())

    batch = Batch(
        fichier=PurePath(filename.replace("\\", "/")).name[:200],
        empreinte=hashlib.sha256(content).hexdigest(),
        utilisateur_id=user.id,
        nb_transactions=len(clean),
        rapport=report.as_dict(),
    )
    db.add(batch)
    db.flush()
    rows = clean[COLUMNS].assign(lot_id=batch.id)
    rows["ts"] = pd.Series([t.to_pydatetime() for t in rows["ts"]], index=rows.index, dtype=object)
    db.execute(insert(Transaction), rows.to_dict("records"))
    audit(db, user.id, "import", lot=batch.id, lignes=len(clean), rejets=report.lignes_rejetees)
    db.commit()
    return batch


def list_batches(db: Session, limit: int, offset: int) -> list[dict]:
    query = (
        select(Batch, User.nom, Run)
        .join(User, User.id == Batch.utilisateur_id)
        .outerjoin(Run, Run.lot_id == Batch.id)
        .order_by(Batch.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return [
        {
            "id": b.id, "fichier": b.fichier, "importe_le": b.importe_le, "importe_par": nom,
            "nb_transactions": b.nb_transactions, "rapport": b.rapport,
            "analyse_id": r.id if r else None, "nb_alertes": r.nb_alertes if r else None,
            "version_modele": r.version_modele if r else None, "analyse_le": r.execute_le if r else None,
        }
        for b, nom, r in db.execute(query)
    ]  # fmt: skip
