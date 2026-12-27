"""Étape 3 : comparaison des candidats, entraînement final et journalisation MLflow."""

import hashlib
import json

import joblib
import mlflow
import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import MODELS, PROCESSED, REPORTS, load_params
from fraud_detection.models.ensemble import EnsembleClassifier
from fraud_detection.models.training import train_bundle
from fraud_detection.pipeline import tracking


def main() -> None:
    params = load_params()
    train_path = PROCESSED / "train.parquet"
    train, valid = pd.read_parquet(train_path), pd.read_parquet(PROCESSED / "valid.parquet")
    extra = pd.read_parquet(PROCESSED / "train_genere.parquet")
    medians = json.loads((PROCESSED / "medianes_categories.json").read_text(encoding="utf-8"))

    # Version déterministe : mêmes données + mêmes paramètres = même version.
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode())
    digest.update(pd.util.hash_pandas_object(train, index=False).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(extra, index=False).to_numpy().tobytes())
    version = f"{__version__}+{digest.hexdigest()[:8]}"

    tracking.setup()
    with mlflow.start_run(run_name=f"entrainement {version}") as run:
        bundle, results, study = train_bundle(train, valid, medians, params, version, extra)

        vote = bundle.classifier if isinstance(bundle.classifier, EnsembleClassifier) else None
        fitted = dict(zip(vote.names, vote.models, strict=True)) if vote else {}
        for name, spec in params["train"]["candidates"].items():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({"kind": spec["kind"], **{k: v for k, v in spec.items() if k not in ("kind", "params")}})
                mlflow.log_params(spec["params"])
                mlflow.log_metrics(results[name])
                if name in fitted:  # courbe d'apprentissage du réseau retenu
                    for epoch, loss in enumerate(getattr(fitted[name], "history", []), 1):
                        mlflow.log_metric("perte_apprentissage", loss, step=epoch)

        # Le modèle retenu n'est connu qu'ici : il est ajouté au nom pour être lisible dans la liste des runs.
        mlflow.set_tags({"version": version, "etape": "train", "mlflow.runName": f"{bundle.model_name} | {version}"})
        mlflow.log_params(
            {
                "modele_retenu": bundle.model_name,
                "alpha": bundle.alpha,
                **{f"poids_{k}": v for k, v in bundle.weights.items()},
                "beta": round(1 - bundle.alpha, 4),
                "seed": params["seed"],
                "lignes_train": len(train),
                "lignes_generees": len(extra),
                "poids_generees": params["generation"]["poids"],
                "lignes_valid": len(valid),
                **{f"seuil_{k}": v for k, v in bundle.thresholds.items()},
            }
        )
        mlflow.log_metrics(results[bundle.model_name])
        for item in study:
            mlflow.log_metric("fusion_pr_auc_valid", item["pr_auc"], step=int(round(item["alpha"] * 100)))

        MODELS.mkdir(exist_ok=True)
        (REPORTS / "plots").mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODELS / "bundle.joblib", compress=3)
        (MODELS / "run_info.json").write_text(
            json.dumps({"run_id": run.info.run_id, "version": version, "modele": bundle.model_name}, indent=2),
            encoding="utf-8",
        )
        summary = {
            "version": version,
            "modele_retenu": bundle.model_name,
            "lignes_origine": len(train),
            "lignes_generees": len(extra),
            "candidats": results,
            "poids_modeles": bundle.weights,
            "historique_keras": next((m.history for m in fitted.values() if hasattr(m, "history")), []),
            "alpha": bundle.alpha,
            "seuils": bundle.thresholds,
        }
        (REPORTS / "entrainement.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(study).to_csv(REPORTS / "plots" / "fusion.csv", index=False)
        mlflow.log_artifact(REPORTS / "entrainement.json")
        mlflow.log_artifact(REPORTS / "plots" / "fusion.csv")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
