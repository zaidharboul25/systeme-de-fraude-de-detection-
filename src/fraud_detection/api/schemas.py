"""Schémas d'entrée stricts : un champ inconnu est refusé."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Role = Literal["analyste", "superviseur", "administrateur"]
Statut = Literal["a_examiner", "confirmee", "ecartee", "resolue"]
Niveau = Literal["moyen", "eleve", "critique"]
Email = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")]
Password = Annotated[str, StringConstraints(min_length=10, max_length=72)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginIn(Strict):
    email: Email
    mot_de_passe: str = Field(min_length=1, max_length=200)


class UserCreate(Strict):
    nom: Name
    email: Email
    mot_de_passe: Password
    role: Role


class UserPatch(Strict):
    nom: Name | None = None
    role: Role | None = None
    actif: bool | None = None
    mot_de_passe: Password | None = None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    nom: str
    email: str
    role: Role
    actif: bool


class RunIn(Strict):
    lot_id: int = Field(gt=0)


class AlertPatch(Strict):
    statut: Statut | None = None
    commentaire: str | None = Field(default=None, max_length=2000)
    assigne_a: int | None = None


class Thresholds(Strict):
    moyen: float = Field(gt=0, le=100)
    eleve: float = Field(gt=0, le=100)
    critique: float = Field(gt=0, le=100)


class ConfigPatch(Strict):
    numero_registre: int | None = Field(default=None, gt=0, description="Version du registre MLflow ; null : modèle local (DVC)")
    alpha: float | None = Field(default=None, ge=0, le=1)
    seuils: Thresholds | None = None
    reinitialiser: bool = False


class TraceIn(Strict):
    """Transaction à faire passer dans le pipeline. Les valeurs restent brutes : la validation fait partie de la démonstration."""

    id_transaction: str = Field(default="demo-directe", max_length=200)
    ts: str = Field(max_length=200)
    id_client: str = Field(max_length=200)
    id_commercant: str = Field(default="M00001", max_length=200)
    categorie: str = Field(max_length=200)
    montant: float | str
    canal: str = Field(max_length=200)
    ville: str = Field(default="", max_length=200)
    pays: str = Field(max_length=200)
    type_carte: str = Field(default="debit", max_length=200)


class QuestionIn(Strict):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=500)]
    alerte_id: int | None = Field(default=None, gt=0)
