"""Comptes, mots de passe (bcrypt), jetons (JWT) et journal d'audit."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fraud_detection.config import get_settings
from fraud_detection.db.models import AuditLog, User
from fraud_detection.services.errors import Conflict, NotFound, ServiceError, Unauthorized

_DUMMY = bcrypt.hashpw(b"compte-inexistant", bcrypt.gensalt())


def hash_password(password: str) -> str:
    if len(password.encode()) > 72:
        raise ServiceError("Le mot de passe ne doit pas dépasser 72 octets.")
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def audit(db: Session, user_id: int | None, action: str, **detail) -> None:
    """Consigne une action, sans donnée client ni secret."""
    db.add(AuditLog(utilisateur_id=user_id, action=action, detail=detail))


def login(db: Session, email: str, password: str) -> tuple[str, User]:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    # Un hash est toujours vérifié : le temps de réponse ne révèle pas l'existence du compte.
    valid = bcrypt.checkpw(password.encode()[:72], user.mot_de_passe_hash.encode() if user else _DUMMY)
    if not (user and valid and user.actif):
        audit(db, user.id if user else None, "connexion_refusee")
        db.commit()
        raise Unauthorized("Adresse e-mail ou mot de passe incorrect.")
    audit(db, user.id, "connexion")
    db.commit()
    settings = get_settings()
    expires = datetime.now(UTC) + timedelta(minutes=settings.jwt_ttl_minutes)
    return jwt.encode({"sub": str(user.id), "exp": expires}, settings.signing_key(), algorithm="HS256"), user


def user_from_token(db: Session, token: str) -> User:
    try:
        payload = jwt.decode(token, get_settings().signing_key(), algorithms=["HS256"], options={"require": ["exp", "sub"]})
        user = db.get(User, int(payload["sub"]))
    except (jwt.PyJWTError, ValueError) as exc:
        raise Unauthorized("Session expirée ou invalide. Reconnectez-vous.") from exc
    if user is None or not user.actif:  # un compte désactivé perd l'accès immédiatement
        raise Unauthorized("Ce compte n'est plus actif.")
    return user


def create_user(db: Session, nom: str, email: str, password: str, role: str, actor: int | None) -> User:
    email = email.strip().lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise Conflict("Un compte existe déjà avec cette adresse.")
    user = User(nom=nom.strip(), email=email, mot_de_passe_hash=hash_password(password), role=role)
    db.add(user)
    db.flush()
    audit(db, actor, "creation_compte", compte=user.id, role=role)
    db.commit()
    return user


def update_user(db: Session, user_id: int, changes: dict, actor: User) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise NotFound("Compte introuvable.")
    loses_admin = changes.get("role", user.role) != "administrateur" or changes.get("actif", user.actif) is False
    if user.role == "administrateur" and user.actif and loses_admin:
        others = select(func.count()).where(User.role == "administrateur", User.actif, User.id != user.id)
        if not db.scalar(others):
            raise Conflict("Impossible : c'est le dernier administrateur actif.")
    password = changes.pop("mot_de_passe", None)
    for key, value in changes.items():
        setattr(user, key, value)
    if password:
        user.mot_de_passe_hash = hash_password(password)
    audit(
        db,
        actor.id,
        "modification_compte",
        compte=user.id,
        champs=sorted([*changes, *(["mot_de_passe"] if password else [])]),
    )
    db.commit()
    return user
