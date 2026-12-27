"""Étape 6 : enregistrement dans le registre MLflow, avec promotion contrôlée en « champion »."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from fraud_detection.config import MODELS, PROCESSED, REGISTERED_MODEL, REPORTS, ROOT, load_params
from fraud_detection.features.build import FEATURES
from fraud_detection.pipeline import tracking


def _promote_champion(client: MlflowClient, number: str | int, models_dir: Path) -> None:
    """Remplace atomiquement champion.joblib et met à jour l'alias MLflow champion."""
    source = models_dir / "bundle.joblib"
    target = models_dir / "champion.joblib"
    if not source.exists():
        raise FileNotFoundError(f"Artefact candidat introuvable : {source}")

    try:
        previous_version = client.get_model_version_by_alias(REGISTERED_MODEL, "champion").version
    except Exception:
        previous_version = None

    fd, tmp_name = tempfile.mkstemp(prefix="champion_", suffix=".tmp", dir=models_dir)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(source, tmp_path)
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", number)
        try:
            os.replace(tmp_path, target)
        except Exception:
            if previous_version is not None:
                client.set_registered_model_alias(REGISTERED_MODEL, "champion", previous_version)
            else:
                client.delete_registered_model_alias(REGISTERED_MODEL, "champion")
            raise
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def main() -> None:
    gate = load_params()["promotion"]
    info = json.loads((MODELS / "run_info.json").read_text(encoding="utf-8"))
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    example = pd.read_parquet(PROCESSED / "test.parquet")[FEATURES].head(5)
    comparison = json.loads((REPORTS / "comparaison.json").read_text(encoding="utf-8"))
    checks = {
        "pr_auc_minimale": metrics["pr_auc"] >= gate["min_pr_auc"],
        "gain_sur_baseline": metrics["pr_auc"] - metrics["baseline_pr_auc"] >= gate["min_gain_vs_baseline"],
        "pas_de_regression": comparison["test"]["gain_pr_auc"]["ecart"] >= -gate["max_regression"],
    }

    tracking.setup()
    client = MlflowClient()
    with mlflow.start_run(run_id=info["run_id"]):
        import joblib

        output = joblib.load(MODELS / "bundle.joblib").score(example)
        logged = mlflow.pyfunc.log_model(
            name="model",
            python_model=tracking.FraudPyfunc(),
            artifacts={"bundle": str(MODELS / "bundle.joblib")},
            code_paths=[str(ROOT / "src" / "fraud_detection")],
            signature=infer_signature(example, output),
            input_example=example,
            pip_requirements=str(ROOT / "requirements.txt"),
            registered_model_name=REGISTERED_MODEL,
        )
    number = logged.registered_model_version
    client.set_model_version_tag(REGISTERED_MODEL, number, "version", info["version"])
    client.set_registered_model_alias(REGISTERED_MODEL, "challenger", number)
    promoted = all(checks.values())
    if promoted:
        # Promotion atomique : champion.joblib et l'alias MLflow restent cohérents.
        _promote_champion(client, number, MODELS)
    # L'application sert le champion : un modèle refusé ne remplace jamais celui en place.
    result = {
        "nom": REGISTERED_MODEL,
        "numero": int(number),
        "version": info["version"],
        "controles": checks,
        "champion": promoted,
    }
    (MODELS / "registre.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
