"""Accès MLflow partagé par les étapes et par l'API."""

import os

os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "8")

import mlflow
import pandas as pd

from fraud_detection.config import EXPERIMENT, ROOT, get_settings


def setup() -> None:
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        remote = get_settings().mlflow_tracking_uri.startswith("http")
        location = None if remote else (ROOT / "mlruns").as_uri()
        mlflow.create_experiment(EXPERIMENT, artifact_location=location)
    mlflow.set_experiment(EXPERIMENT)


class FraudPyfunc(mlflow.pyfunc.PythonModel):
    """Modèle MLflow : variables en entrée, scores et niveau en sortie."""

    def load_context(self, context) -> None:
        import joblib

        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.bundle.score(model_input)
