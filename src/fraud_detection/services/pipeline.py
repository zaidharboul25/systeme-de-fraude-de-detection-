"""Pipeline rendu visible : état réel des étapes et exécution pas à pas d'une transaction.

Rien n'est simulé : la trace appelle les mêmes fonctions que l'import et l'analyse d'un lot, avec le
modèle actif. Elle n'écrit rien en base.
"""

from __future__ import annotations

import io
import json
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fraud_detection.config import MODELS, REPORTS, ROOT
from fraud_detection.data.schema import COLUMNS, read_file, validate
from fraud_detection.db.models import Alert, Analysis, Batch, Run, Transaction
from fraud_detection.features.build import CATEGORICAL, FEATURES, LABELS, NUMERIC, build_features
from fraud_detection.models.bundle import levels_from_score
from fraud_detection.models.ensemble import EnsembleClassifier, apply_calibration
from fraud_detection.services import analysis, scoring

_warmed_versions: set[str] = set()
_OOD_Z_THRESHOLD = 6.0


def detect_extreme_values(row: pd.Series, z: np.ndarray, bundle) -> list[dict]:
    """Détecte les variables numériques hors distribution d'entraînement (lecture seule)."""
    scaler = bundle.preprocessor.named_transformers_.get("num")
    if scaler is None or not hasattr(scaler, "mean_"):
        return []
    warnings: list[dict] = []
    for i, col in enumerate(NUMERIC):
        val = float(row[col])
        z_val = float(z[0, i])
        clipped = (col == "ratio_montant_categorie" and val >= 200.0) or (col == "ratio_montant_client" and val >= 100.0)
        if clipped or abs(z_val) >= _OOD_Z_THRESHOLD:
            warnings.append(
                {
                    "variable": col,
                    "libelle": LABELS[col],
                    "valeur": round(val, 4),
                    "z_score": round(z_val, 2),
                    "borne_atteinte": bool(clipped),
                    "message": (
                        f"{LABELS[col]} hors distribution (z={z_val:+.1f}σ"
                        + (", valeur écrêtée à la borne maximale" if clipped else "")
                        + ") : risque de saturation sur les modèles neuronaux."
                    ),
                }
            )
    return warnings


# --- Vue d'ensemble -------------------------------------------------------------------------------
def dvc_stages() -> list[dict]:
    """Étapes réellement exécutées, telles que DVC les a verrouillées."""
    path = ROOT / "dvc.lock"
    if not path.is_file():
        return []
    stages = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("stages", {})
    return [
        {
            "etape": name,
            "commande": stage["cmd"],
            "entrees": [d["path"] for d in stage.get("deps", [])],
            "sorties": [
                {"chemin": o["path"], "taille": o.get("size", 0), "empreinte": o.get("md5", "")} for o in stage.get("outs", [])
            ],
        }
        for name, stage in stages.items()
    ]


def overview(db: Session) -> dict:
    report = scoring.read_report
    registry = MODELS / "registre.json"

    def count(column) -> int:
        return db.scalar(select(func.count(column))) or 0

    statuses = dict(db.execute(select(Alert.statut, func.count()).group_by(Alert.statut)).tuples().all())
    entrainement, evaluation = report("entrainement.json"), report("evaluation.json")
    # Le numéro affiché est celui du serveur MLflow connecté ; à défaut, celui du dernier enregistrement local.
    registered = next((v for v in scoring.list_versions() if v["version"] == entrainement.get("version")), None)
    if registered:
        register = {"numero": registered["numero"], "champion": "champion" in registered["alias"]}
    else:
        register = json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    return {
        "actif": scoring.describe(db),
        "entrainement": {
            "qualite": report("qualite_donnees.json").get("transactions_50000.csv", {}),
            "generation": report("generation.json").get("apprentissage", {}),
            "lignes_origine": entrainement.get("lignes_origine"),
            "lignes_generees": entrainement.get("lignes_generees"),
            "candidats": len(entrainement.get("candidats", {})),
            "modele_retenu": entrainement.get("modele_retenu"),
            "poids_modeles": entrainement.get("poids_modeles", {}),
            "version": entrainement.get("version"),
            "historique_keras": entrainement.get("historique_keras", []),
            "transactions_test": evaluation.get("transactions_test"),
            "pr_auc": evaluation.get("score_risque", {}).get("pr_auc"),
            "precision_top_100": evaluation.get("precision_top_100"),
            "modeles": evaluation.get("modeles", {}),
            "gain": report("comparaison.json").get("test", {}).get("gain_pr_auc", {}),
            "registre": register,
            "execute_le": (REPORTS / "entrainement.json").stat().st_mtime if entrainement else None,
        },
        "production": {
            "lots": count(Batch.id),
            "transactions": count(Transaction.id),
            "analyses": count(Analysis.id),
            "alertes": count(Alert.id),
            "decidees": sum(n for status, n in statuses.items() if status != "a_examiner"),
        },
        "etapes": dvc_stages(),
    }


# --- Exemples -------------------------------------------------------------------------------------
def examples(db: Session) -> list[dict]:
    """Transactions réellement importées, une par niveau, et une ligne volontairement invalide."""
    out = []
    for level in ("critique", "eleve", "moyen", "faible"):
        order = Analysis.score_risque.desc() if level == "critique" else Analysis.id.desc()
        row = db.execute(
            select(Transaction, Analysis.score_risque, Run.version_modele)
            .join(Analysis, Analysis.transaction_id == Transaction.id).join(Run, Run.id == Analysis.journal_id)
            .where(Analysis.niveau == level).order_by(order, Analysis.id).limit(1)
        ).first()  # fmt: skip
        if row:
            tx, score, version = row
            record = {c: getattr(tx, c) for c in COLUMNS}
            record["ts"] = tx.ts.isoformat()
            out.append({"niveau": level, "transaction": record, "score_enregistre": score, "version_enregistree": version})
    if out:
        broken = out[-1]["transaction"] | {"id_transaction": "demo-ligne-invalide", "montant": "-50"}
        out.append({"niveau": "invalide", "transaction": broken, "score_enregistre": None, "version_enregistree": None})
    return out


# --- Exécution pas à pas --------------------------------------------------------------------------
def trace(db: Session, record: dict) -> dict:
    """Fait passer une transaction dans tout le système et mesure chaque étape sans inférence redondante."""
    bundle, alpha, thresholds = scoring.active(db)
    if bundle.version not in _warmed_versions:
        bundle.score(pd.DataFrame([getattr(bundle, "reference_row", None) or _warmup()]))
        _warmed_versions.add(bundle.version)
    steps: list[dict] = []

    @contextmanager
    def step(key: str):
        entry = {"etape": key, "resultat": {}}
        begin = perf_counter()
        yield entry["resultat"]
        entry["duree_ms"] = round(1000 * (perf_counter() - begin), 2)
        steps.append(entry)

    def answer(**result) -> dict:
        total = round(sum(s["duree_ms"] for s in steps), 2)
        return {"version_modele": bundle.version, "etapes": steps, "duree_totale_ms": total} | result

    with step("reception") as out:
        buffer = io.StringIO()
        pd.DataFrame([record]).to_csv(buffer, index=False)
        raw, malformed = read_file(buffer.getvalue().encode(), "transaction.csv", max_rows=1)
        out.update(octets=len(buffer.getvalue().encode()), colonnes=len(raw.columns))

    with step("validation") as out:
        clean, report = validate(raw, malformed)
        out.update(acceptee=report.lignes_valides == 1, rejets=report.rejets, avertissements=report.avertissements)
    if not report.lignes_valides:
        return answer(acceptee=False)

    ts = clean["ts"].iloc[0]
    with step("historique") as out:
        history = analysis.known_history(db, None, set(clean["id_client"]), ts.to_pydatetime())
        past = history[(history["ts"] < ts) & (history["id_transaction"] != clean["id_transaction"].iloc[0])]
        known = bool(scoring.reference_clients()["id_client"].isin(clean["id_client"]).any())
        out.update(client_connu=known, operations=len(past), montant_moyen=float(past["montant"].mean()) if len(past) else None)

    with step("variables") as out:
        x = build_features(clean, scoring.reference_clients(), bundle.category_medians, history)
        z = bundle.preprocessor.transform(x[FEATURES])
        row = x.iloc[0]
        ood_warnings = detect_extreme_values(row, z, bundle)
        out.update(
            nombre=len(FEATURES),
            colonnes_modele=int(z.shape[1]),
            hors_distribution=ood_warnings,
            valeurs=[
                {"variable": c, "libelle": LABELS[c], "valeur": str(row[c]) if c in CATEGORICAL else round(float(row[c]), 4)}
                for c in FEATURES
            ],
        )

    members = bundle.classifier if isinstance(bundle.classifier, EnsembleClassifier) else None
    cal_probs: dict[str, float] = {}
    if members:
        for name, model, calibrator in zip(members.names, members.models, members.calibrators, strict=True):
            with step("modele") as out:
                raw_p = float(model.predict_proba(z)[0, 1])
                cal_p = float(apply_calibration(calibrator, np.array([raw_p]))[0])
                cal_probs[name] = cal_p
                out.update(modele=name, algorithme=type(model).__name__, sortie_brute=raw_p, probabilite=cal_p)
        raw_ensemble_p = float(np.average(list(cal_probs.values()), axis=0, weights=members.weights))
        fraud_prob = float(apply_calibration(bundle.calibrator, np.array([raw_ensemble_p]))[0])
    else:
        with step("modele") as out:
            raw_p = float(bundle.classifier.predict_proba(z)[0, 1])
            fraud_prob = float(apply_calibration(bundle.calibrator, np.array([raw_p]))[0])
            raw_ensemble_p = raw_p
            out.update(modele=bundle.model_name, algorithme=type(bundle.classifier).__name__, sortie_brute=raw_p)
            out["probabilite"] = fraud_prob

    with step("anomalie") as out:
        raw_anom = float(-bundle.anomaly.score_samples(z)[0])
        low, high = bundle.anomaly_bounds
        anom_score = float(np.clip((raw_anom - low) / (high - low), 0, 1))
        out.update(score=anom_score, score_brut=round(raw_anom, 6), bornes=[round(float(low), 6), round(float(high), 6)])

    with step("fusion") as out:
        risk_score = float(100.0 * (alpha * fraud_prob + (1.0 - alpha) * anom_score))
        niveau = str(levels_from_score(np.array([risk_score]), thresholds)[0])
        out.update(
            poids=bundle.weights, alpha=alpha, beta=round(1 - alpha, 4), seuils=thresholds,
            probabilite_ensemble_brute=round(raw_ensemble_p, 6),
            probabilite_fraude=fraud_prob, score_anomalie=anom_score,
            score_anomalie_brut=round(raw_anom, 6),
            score_risque=risk_score, niveau=niveau,
        )  # fmt: skip

    alert = niveau != "faible"
    with step("explication") as out:
        out.update(alerte=bool(alert), facteurs=bundle.explain(x)[0], hors_distribution=ood_warnings)
    return answer(
        acceptee=True,
        score_risque=risk_score,
        niveau=niveau,
        alerte=bool(alert),
        alertes_hors_distribution=ood_warnings,
    )


def _warmup() -> dict:
    """Ligne neutre pour les versions enregistrées avant l'ajout de l'opération de référence."""
    return {c: 0.0 for c in FEATURES if c not in CATEGORICAL} | dict.fromkeys(CATEGORICAL, "inconnu")
