"""Étape 4 : évaluation sur la période de test, jamais utilisée auparavant."""

import json

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraud_detection.config import MODELS, PROCESSED, RAW, REPORTS, load_params
from fraud_detection.features.build import FEATURES, LABELS
from fraud_detection.models import metrics as m
from fraud_detection.models.bundle import LEVELS, FraudBundle, make_preprocessor
from fraud_detection.models.drift import compute_drift
from fraud_detection.models.training import fit_classifier, rule_baseline
from fraud_detection.pipeline import tracking

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#e4e7ec"


def leakage_ablation(bundle: FraudBundle, train: pd.DataFrame, test: pd.DataFrame, params: dict) -> float:
    """PR-AUC obtenue si l'on ajoutait la variable artefact (catégorie différente de celle du commerçant)."""
    tx = pd.read_parquet(PROCESSED / "transactions.parquet").set_index("id_transaction")
    merchants = pd.read_csv(RAW / "commercants.csv").drop_duplicates("id_commercant").set_index("id_commercant")
    flag = (tx["categorie"] != tx["id_commercant"].map(merchants["categorie"])).astype(float)
    pre = make_preprocessor().fit(train[FEATURES])
    ztr = np.column_stack([pre.transform(train[FEATURES]), train["id_transaction"].map(flag)])
    zte = np.column_stack([pre.transform(test[FEATURES]), test["id_transaction"].map(flag)])
    candidates = params["train"]["candidates"]
    spec = candidates[bundle.model_name]
    if spec["kind"] == "ensemble":
        spec = candidates[spec["membres"][0]]
    model = fit_classifier(spec, ztr, train["is_fraud"].to_numpy(), params["seed"])
    return float(average_precision_score(test["is_fraud"], model.predict_proba(zte)[:, 1]))


def error_analysis(test: pd.DataFrame, scored: pd.DataFrame) -> dict:
    y, flagged = test["is_fraud"] == 1, scored["niveau"] != "faible"
    cols = ["est_nuit", "hors_pays", "hors_ville_client", "nb_10min", "ratio_montant_categorie"]
    groups = {"faux_positifs": flagged & ~y, "faux_negatifs": ~flagged & y, "vrais_positifs": flagged & y}
    return {
        name: {"n": int(mask.sum()), **{c: round(float(test.loc[mask, c].mean()), 3) for c in cols if mask.any()}}
        for name, mask in groups.items()
    }


def make_plots(y, scored, baseline, conf, calib) -> list:
    out = REPORTS / "plots"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#98a2b3"})

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
    for name, s, color in [("Score de risque", scored["score_risque"], BLUE), ("Baseline (règles)", baseline, ORANGE)]:
        precision, recall, _ = precision_recall_curve(y, s)
        ax.plot(recall, precision, color=color, lw=2, label=f"{name} (PR-AUC {average_precision_score(y, s):.2f})")
    ax.set(xlabel="Rappel", ylabel="Précision", title="Courbe précision-rappel, période de test", ylim=(0, 1.03))
    ax.grid(color=GRID, lw=1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "courbe_pr.png")

    fig2, ax = plt.subplots(figsize=(4.6, 4), dpi=140)
    grid = np.array([[conf["vn"], conf["fp"]], [conf["fn"], conf["vp"]]])
    ax.imshow(np.log1p(grid), cmap="Blues")
    for (i, j), v in np.ndenumerate(grid):
        dark = np.log1p(v) > np.log1p(grid).max() * 0.6
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14, color="white" if dark else INK)
    ax.set_xticks([0, 1], ["Non signalée", "Signalée"])
    ax.set_yticks([0, 1], ["Légitime", "Fraude"])
    ax.set_title("Matrice de confusion (seuil moyen)")
    fig2.tight_layout()
    fig2.savefig(out / "matrice_confusion.png")

    fig3, ax = plt.subplots(figsize=(5, 4.2), dpi=140)
    ax.plot([0, 1], [0, 1], color="#667085", lw=1.5, ls=(0, (6, 4)), label="Calibration parfaite")
    ax.plot(
        [c["proba_moyenne"] for c in calib],
        [c["taux_observe"] for c in calib],
        color=BLUE,
        lw=2,
        marker="o",
        ms=8,
        label="Modèle",
    )
    ax.set(xlabel="Probabilité moyenne prédite", ylabel="Taux de fraude observé", title="Calibration, période de test")
    ax.grid(color=GRID, lw=1)
    ax.legend(frameon=False)
    fig3.tight_layout()
    fig3.savefig(out / "calibration.png")
    plt.close("all")
    return [out / n for n in ("courbe_pr.png", "matrice_confusion.png", "calibration.png")]


def main() -> None:
    params = load_params()
    bundle: FraudBundle = joblib.load(MODELS / "bundle.joblib")
    info = json.loads((MODELS / "run_info.json").read_text(encoding="utf-8"))
    train, test = pd.read_parquet(PROCESSED / "train.parquet"), pd.read_parquet(PROCESSED / "test.parquet")
    test = test.reset_index(drop=True)
    y = test["is_fraud"].to_numpy(int)
    scored = bundle.score(test)
    risk, baseline = scored["score_risque"].to_numpy(), rule_baseline(test)

    at = {
        "moyen": m.at_threshold(y, (scored["niveau"] != "faible").to_numpy()),
        "eleve": m.at_threshold(y, scored["niveau"].isin(["eleve", "critique"]).to_numpy()),
        "critique": m.at_threshold(y, (scored["niveau"] == "critique").to_numpy()),
    }
    calib = m.calibration_table(y, scored["probabilite_fraude"].to_numpy())
    # SHAP exact est coûteux hors XGBoost : l'importance est alors estimée sur un échantillon.
    members = bundle.member_probabilities(test)
    explained = test if type(bundle.classifier).__name__ == "XGBClassifier" else test.sample(300, random_state=0)
    importance = bundle.contributions(explained).abs().mean().groupby(LABELS).sum().sort_values(ascending=False)
    result = {
        "version": bundle.version,
        "modele": bundle.model_name,
        "periode_test": [str(test["ts"].min())[:10], str(test["ts"].max())[:10]],
        "transactions_test": len(test),
        "fraudes_test": int(y.sum()),
        "score_risque": m.ranking(y, risk) | {"pr_auc_ic95": m.bootstrap_pr_auc(y, risk, params["seed"])},
        "classification_seule": m.ranking(y, scored["probabilite_fraude"].to_numpy()),
        "modeles": {
            name: {"poids": bundle.weights[name], "brier": m.brier(y, p)}
            | m.ranking(y, p)
            | m.at_threshold(y, p >= 0.5)
            | {"precision_top_100": m.precision_at_k(y, p, 100)}
            for name, p in members.items()
        },
        "anomalie_seule": m.ranking(y, scored["score_anomalie"].to_numpy()),
        "baseline_regles": m.ranking(y, baseline) | m.at_threshold(y, baseline >= 0.4),
        "brier": m.brier(y, scored["probabilite_fraude"].to_numpy()),
        "precision_top_50": m.precision_at_k(y, risk, 50),
        "precision_top_100": m.precision_at_k(y, risk, 100),
        "seuils": bundle.thresholds,
        "alpha": bundle.alpha,
        "par_seuil": at,
        "repartition_niveaux": {lvl: int((scored["niveau"] == lvl).sum()) for lvl in LEVELS},
        "calibration": calib,
        "analyse_erreurs": error_analysis(test, scored),
        "ablation_fuite_pr_auc": leakage_ablation(bundle, train, test, params),
        "importance": [{"facteur": k, "importance": round(float(v), 4)} for k, v in importance.items()],
        "derive_train_test": compute_drift(bundle.drift_profile, test[FEATURES]),
    }
    precision, recall, _ = precision_recall_curve(y, risk)
    # Un point par valeur de rappel : garde toute la courbe, y compris les scores les plus élevés.
    curve = pd.DataFrame({"rappel": recall, "precision": precision}).groupby("rappel", as_index=False)["precision"].max()
    curve.to_csv(REPORTS / "plots" / "courbe_pr.csv", index=False)
    result["courbe_pr"] = curve.round(4).to_dict("list")
    (REPORTS / "evaluation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    flat = {
        "pr_auc": result["score_risque"]["pr_auc"],
        "roc_auc": result["score_risque"]["roc_auc"],
        "precision": at["moyen"]["precision"],
        "rappel": at["moyen"]["rappel"],
        "f1": at["moyen"]["f1"],
        "f1_seuil_eleve": at["eleve"]["f1"],
        "brier": result["brier"],
        "precision_top_100": result["precision_top_100"],
        "baseline_pr_auc": result["baseline_regles"]["pr_auc"],
    }
    (REPORTS / "metrics.json").write_text(json.dumps(flat, indent=2), encoding="utf-8")
    plots = make_plots(y, scored, baseline, at["moyen"], calib)

    tracking.setup()
    with mlflow.start_run(run_id=info["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in flat.items()})
        mlflow.log_artifact(REPORTS / "evaluation.json")
        for path in plots:
            mlflow.log_artifact(path, "plots")
    print(json.dumps(flat, indent=2))


if __name__ == "__main__":
    main()
