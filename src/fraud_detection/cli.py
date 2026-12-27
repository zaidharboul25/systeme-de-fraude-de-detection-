"""Commandes d'administration : `fraud init`, `fraud demo`, `fraud purge`."""

from __future__ import annotations

import argparse
import hashlib
from datetime import timedelta

from sqlalchemy import delete, select

from fraud_detection.config import SAMPLES, get_settings
from fraud_detection.db.models import Batch, Run, User, now
from fraud_detection.db.session import init_db, new_session
from fraud_detection.services import analysis, auth, imports

ACCOUNTS = [
    ("Administrateur démo", "admin@demo.ma", "administrateur", "demo_admin_password"),
    ("Analyste démo", "analyste@demo.ma", "analyste", "demo_analyste_password"),
    ("Superviseur démo", "superviseur@demo.ma", "superviseur", "demo_superviseur_password"),
]


def init() -> None:
    """Crée les tables et les comptes dont le mot de passe est défini dans l'environnement."""
    init_db()
    settings = get_settings()
    with new_session() as db:
        for nom, email, role, variable in ACCOUNTS:
            password = getattr(settings, variable)
            if db.scalar(select(User.id).where(User.email == email)):
                print(f"{email} : déjà présent")
            elif not password:
                print(f"{email} : ignoré, {variable.upper()} n'est pas défini")
            elif settings.is_production and password.startswith("Demo-"):
                raise SystemExit("Les mots de passe de démonstration sont interdits en production.")
            else:
                auth.create_user(db, nom, email, password, role, None)
                print(f"{email} : créé ({role})")


def demo() -> None:
    """Importe et analyse la première quinzaine de juin, période jamais vue par le modèle."""
    init()
    path = SAMPLES / "transactions_juin_1.csv"
    content = path.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    with new_session() as db:
        batch = db.scalar(select(Batch).where(Batch.empreinte == fingerprint))
        if batch is None:
            user = db.scalar(select(User).where(User.role == "analyste")) or db.scalar(select(User))
            if user is None:
                raise SystemExit("Aucun compte : définissez les mots de passe de démonstration dans .env.")
            batch = imports.import_file(db, content, path.name, user)
        if db.scalar(select(Run.id).where(Run.lot_id == batch.id)):
            print(f"Le lot {batch.id} a déjà été analysé, rien à faire.")
            return
        user = db.get(User, batch.utilisateur_id)
        run = analysis.run_analysis(db, batch.id, user)
        print(f"Lot {batch.id} : {run.nb_transactions} transactions, {run.nb_alertes} alertes")


def purge(days: int) -> None:
    """Politique de conservation : supprime les lots importés depuis plus de `days` jours."""
    init_db()
    with new_session() as db:
        result = db.execute(delete(Batch).where(Batch.importe_le < now() - timedelta(days=days)))
        auth.audit(db, None, "purge", jours=days, lots=result.rowcount)
        db.commit()
        print(f"{result.rowcount} lot(s) supprimé(s)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="fraud", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help=init.__doc__)
    sub.add_parser("demo", help=demo.__doc__)
    p = sub.add_parser("purge", help=purge.__doc__)
    p.add_argument("--jours", type=int, required=True)
    args = parser.parse_args()
    if args.command == "purge":
        if args.jours < 1:
            parser.error("--jours doit être supérieur ou égal à 1")
        purge(args.jours)
    else:
        {"init": init, "demo": demo}[args.command]()


if __name__ == "__main__":
    main()
