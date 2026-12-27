"""Schéma relationnel (diagramme de classes) : utilisateurs, lots, transactions, analyses, alertes, audit."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, Numeric, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

ROLES = ("analyste", "superviseur", "administrateur")
STATUTS = ("a_examiner", "confirmee", "ecartee", "resolue")
# Transitions autorisées ; rouvrir une alerte résolue est réservé à l'administrateur.
TRANSITIONS = {
    "a_examiner": {"confirmee", "ecartee"},
    "confirmee": {"resolue", "a_examiner"},
    "ecartee": {"resolue", "a_examiner"},
    "resolue": {"a_examiner"},
}


def now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "utilisateurs"
    id: Mapped[int] = mapped_column(primary_key=True)
    nom: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    mot_de_passe_hash: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(20))
    actif: Mapped[bool] = mapped_column(Boolean, default=True)
    cree_le: Mapped[datetime] = mapped_column(DateTime, default=now)


class Batch(Base):
    __tablename__ = "lots"
    id: Mapped[int] = mapped_column(primary_key=True)
    fichier: Mapped[str] = mapped_column(String(200))
    empreinte: Mapped[str] = mapped_column(String(64), index=True)
    importe_le: Mapped[datetime] = mapped_column(DateTime, default=now)
    utilisateur_id: Mapped[int] = mapped_column(ForeignKey("utilisateurs.id"))
    nb_transactions: Mapped[int] = mapped_column(Integer)
    rapport: Mapped[dict] = mapped_column(JSON)


class Transaction(Base):
    __tablename__ = "transactions"
    id: Mapped[int] = mapped_column(primary_key=True)
    lot_id: Mapped[int] = mapped_column(ForeignKey("lots.id", ondelete="CASCADE"), index=True)
    id_transaction: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True)
    id_client: Mapped[str] = mapped_column(String(64), index=True)
    id_commercant: Mapped[str] = mapped_column(String(64))
    categorie: Mapped[str] = mapped_column(String(64))
    montant: Mapped[float] = mapped_column(Numeric(14, 2, asdecimal=False))
    canal: Mapped[str] = mapped_column(String(64))
    ville: Mapped[str] = mapped_column(String(64))
    pays: Mapped[str] = mapped_column(String(64))
    type_carte: Mapped[str] = mapped_column(String(64))


class Run(Base):
    """Journal d'analyse : une exécution du modèle sur un lot."""

    __tablename__ = "journaux_analyse"
    id: Mapped[int] = mapped_column(primary_key=True)
    lot_id: Mapped[int] = mapped_column(ForeignKey("lots.id", ondelete="CASCADE"), unique=True)
    utilisateur_id: Mapped[int] = mapped_column(ForeignKey("utilisateurs.id"))
    execute_le: Mapped[datetime] = mapped_column(DateTime, default=now)
    nb_transactions: Mapped[int] = mapped_column(Integer)
    nb_alertes: Mapped[int] = mapped_column(Integer, default=0)
    statut: Mapped[str] = mapped_column(String(20), default="terminee")
    version_modele: Mapped[str] = mapped_column(String(64))
    configuration: Mapped[dict] = mapped_column(JSON)
    derive: Mapped[list] = mapped_column(JSON, default=list)


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(primary_key=True)
    journal_id: Mapped[int] = mapped_column(ForeignKey("journaux_analyse.id", ondelete="CASCADE"), index=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("transactions.id", ondelete="CASCADE"), unique=True)
    probabilite_fraude: Mapped[float] = mapped_column(Float)
    score_anomalie: Mapped[float] = mapped_column(Float)
    score_risque: Mapped[float] = mapped_column(Float, index=True)
    niveau: Mapped[str] = mapped_column(String(10), index=True)
    modeles: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)  # avis de chaque modèle


class Alert(Base):
    __tablename__ = "alertes"
    id: Mapped[int] = mapped_column(primary_key=True)
    analyse_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), unique=True)
    statut: Mapped[str] = mapped_column(String(12), default="a_examiner", index=True)
    commentaire: Mapped[str] = mapped_column(Text, default="")
    assigne_a: Mapped[int | None] = mapped_column(ForeignKey("utilisateurs.id"), nullable=True, index=True)
    facteurs: Mapped[list] = mapped_column(JSON, default=list)
    creee_le: Mapped[datetime] = mapped_column(DateTime, default=now)
    modifiee_le: Mapped[datetime] = mapped_column(DateTime, default=now)


class AlertEvent(Base):
    __tablename__ = "historique_alertes"
    id: Mapped[int] = mapped_column(primary_key=True)
    alerte_id: Mapped[int] = mapped_column(ForeignKey("alertes.id", ondelete="CASCADE"), index=True)
    utilisateur_id: Mapped[int] = mapped_column(ForeignKey("utilisateurs.id"))
    date: Mapped[datetime] = mapped_column(DateTime, default=now)
    ancien_statut: Mapped[str] = mapped_column(String(12))
    nouveau_statut: Mapped[str] = mapped_column(String(12))
    commentaire: Mapped[str] = mapped_column(Text, default="")


class AuditLog(Base):
    __tablename__ = "journal_audit"
    id: Mapped[int] = mapped_column(primary_key=True)
    date: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    utilisateur_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    action: Mapped[str] = mapped_column(String(60), index=True)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)


class ModelConfig(Base):
    """Configuration active du scoring (une seule ligne)."""

    __tablename__ = "configuration_modele"
    id: Mapped[int] = mapped_column(primary_key=True)
    numero_registre: Mapped[int | None] = mapped_column(Integer, nullable=True)  # None : artefact local suivi par DVC
    alpha: Mapped[float | None] = mapped_column(Float, nullable=True)  # None : valeur issue de l'entraînement
    seuils: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)


Index("ix_transactions_client_ts", Transaction.id_client, Transaction.ts)
