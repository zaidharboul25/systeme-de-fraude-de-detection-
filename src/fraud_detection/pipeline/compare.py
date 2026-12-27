"""Étape 5 : comparaison du nouveau modèle avec le modèle de référence, sur les mêmes transactions.

* test d'origine (juin 2026) : mesure principale, inchangée ;
* test généré : clients jamais vus et situations nouvelles. Il sort du même générateur que les données
  ajoutées à l'apprentissage, ce qui avantage le nouveau modèle ; il vérifie l'acquis, sans plus.
"""

import json

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection.config import MODELS, PROCESSED, REPORTS, load_params
from fraud_detection.models import metrics as m
from fraud_detection.pipeline import tracking


def measure(y: np.ndarray, scored: pd.DataFrame) -> dict:
    risk = scored["score_risque"].to_numpy()
    levels = {"moyen": ["moyen", "eleve", "critique"], "eleve": ["eleve", "critique"], "critique": ["critique"]}
    return m.ranking(y, risk) | {
        "precision_top_100": m.precision_at_k(y, risk, 100),
        "par_seuil": {k: m.at_threshold(y, scored["niveau"].isin(v).to_numpy()) for k, v in levels.items()},
    }


def paired_gain(y: np.ndarray, new: np.ndarray, old: np.ndarray, seed: int, rounds: int = 500) -> dict:
    """Intervalle à 95 % de l'écart de PR-AUC, par rééchantillonnage des mêmes lignes."""
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        gains.append(average_precision_score(y[idx], new[idx]) - average_precision_score(y[idx], old[idx]))
    low, high = np.quantile(gains, [0.025, 0.975])
    return {"ecart": float(average_precision_score(y, new) - average_precision_score(y, old)), "ic95": [float(low), float(high)]}


def main() -> None:
    seed = load_params()["seed"]
    models = {
        "reference": joblib.load(MODELS / "reference" / "bundle_v1.joblib"),
        "nouveau": joblib.load(MODELS / "bundle.joblib"),
    }
    result = {"versions": {k: b.version for k, b in models.items()}}
    for name in ("test", "test_genere"):
        data = pd.read_parquet(PROCESSED / f"{name}.parquet").reset_index(drop=True)
        y = data["is_fraud"].to_numpy(int)
        scored = {k: b.score(data) for k, b in models.items()}
        result[name] = {"transactions": len(data), "fraudes": int(y.sum())}
        result[name] |= {k: measure(y, s) for k, s in scored.items()}
        risks = {k: s["score_risque"].to_numpy() for k, s in scored.items()}
        result[name]["gain_pr_auc"] = paired_gain(y, risks["nouveau"], risks["reference"], seed)
        if "scenario" in data:
            # Part signalée : rappel pour une fraude, fausses alertes pour une situation légitime.
            result[name]["part_signalee_par_scenario"] = {
                str(scenario): {"n": len(idx), "fraude": bool(y[idx[0]])}
                | {k: round(float((s.loc[idx, "niveau"] != "faible").mean()), 4) for k, s in scored.items()}
                for scenario, idx in data.groupby("scenario").groups.items()
            }
    (REPORTS / "comparaison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    tracking.setup()
    info = json.loads((MODELS / "run_info.json").read_text(encoding="utf-8"))
    with mlflow.start_run(run_id=info["run_id"]):
        mlflow.log_metrics(
            {
                "reference_test_pr_auc": result["test"]["reference"]["pr_auc"],
                "gain_test_pr_auc": result["test"]["gain_pr_auc"]["ecart"],
                "test_genere_pr_auc": result["test_genere"]["nouveau"]["pr_auc"],
                "gain_test_genere_pr_auc": result["test_genere"]["gain_pr_auc"]["ecart"],
            }
        )
        mlflow.log_artifact(REPORTS / "comparaison.json")
        mlflow.log_artifact(REPORTS / "generation.json")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
