"""Moteur SQLAlchemy : PostgreSQL en déploiement, SQLite en développement."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from fraud_detection.config import VAR, get_settings
from fraud_detection.db.models import Base


@lru_cache
def get_engine() -> Engine:
    url = get_settings().database_url
    if not url.startswith("sqlite"):
        return create_engine(url, pool_pre_ping=True)
    VAR.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

    @event.listens_for(engine, "connect")
    def _pragmas(conn, _record) -> None:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")

    return engine


def init_db() -> None:
    """Crée les tables, et ajoute les colonnes facultatives apparues depuis l'installation."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    existing = {c["name"] for c in inspect(engine).get_columns("analyses")}
    if "modeles" not in existing:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE analyses ADD COLUMN modeles JSON"))


def new_session() -> Session:
    return sessionmaker(get_engine(), expire_on_commit=False)()


def session_dependency() -> Iterator[Session]:
    with new_session() as db:
        yield db
