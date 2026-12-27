"""Étape 2 : variables, séparation temporelle, historique de référence et fichiers de démonstration."""

import json

import pandas as pd

from fraud_detection.config import PROCESSED, SAMPLES, SYNTHETIC, load_params
from fraud_detection.features.build import build_features, category_medians


def generated(name: str, medians: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Données générées : (transactions, clients, variables), avec les médianes du jeu d'origine."""
    tx = pd.read_csv(SYNTHETIC / f"transactions_{name}.csv", parse_dates=["ts"])
    clients = pd.read_csv(SYNTHETIC / f"clients_{name}.csv", parse_dates=["date_inscription"])
    data = build_features(tx, clients, medians)
    for i, col in enumerate(["id_transaction", "ts"]):
        data.insert(i, col, tx[col])
    return tx, clients, data.assign(is_fraud=tx["is_fraud"], scenario=tx["scenario"])


def main() -> None:
    split = load_params()["split"]
    df = pd.read_parquet(PROCESSED / "transactions.parquet")
    clients = pd.read_parquet(PROCESSED / "clients.parquet")
    train_end, valid_end = pd.Timestamp(split["train_end"]), pd.Timestamp(split["valid_end"])

    medians = category_medians(df[df["ts"] < train_end])  # calculées sur l'apprentissage uniquement
    (PROCESSED / "medianes_categories.json").write_text(json.dumps(medians, indent=2), encoding="utf-8")

    data = build_features(df, clients, medians)
    data.insert(0, "id_transaction", df["id_transaction"])
    data.insert(1, "ts", df["ts"])
    data["is_fraud"] = df["is_fraud"]
    parts = {
        "train": data[data["ts"] < train_end],
        "valid": data[(data["ts"] >= train_end) & (data["ts"] < valid_end)],
        "test": data[data["ts"] >= valid_end],
    }
    for name, part in parts.items():
        part.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        print(f"{name:5s} {len(part):6d} lignes, {int(part['is_fraud'].sum()):4d} fraudes")

    generated("apprentissage", medians)[2].to_parquet(PROCESSED / "train_genere.parquet", index=False)
    new_tx, new_clients, new_data = generated("test", medians)
    new_data[new_data["ts"] >= valid_end].to_parquet(PROCESSED / "test_genere.parquet", index=False)
    new_clients.to_parquet(PROCESSED / "clients_generes.parquet", index=False)  # permet de les importer dans l'application

    # Passé des clients utilisé par l'API : s'arrête avant la période de test, sans label.
    cols = ["id_transaction", "ts", "id_client", "montant"]
    history = pd.concat([d.loc[d["ts"] < valid_end, cols] for d in (df, new_tx)], ignore_index=True)
    history.to_parquet(PROCESSED / "historique.parquet", index=False)

    # Fichiers à importer dans l'application : période de test, sans label.
    SAMPLES.mkdir(parents=True, exist_ok=True)
    june = df[df["ts"] >= valid_end].drop(columns="is_fraud")
    june[june["ts"] < "2026-06-16"].to_csv(SAMPLES / "transactions_juin_1.csv", index=False)
    june[june["ts"] >= "2026-06-16"].to_csv(SAMPLES / "transactions_juin_2.csv", index=False)
    new_june = new_tx[new_tx["ts"] >= valid_end].drop(columns=["is_fraud", "scenario"])
    new_june.to_csv(SAMPLES / "transactions_nouvelles.csv", index=False)
    dirty = june.head(60).copy()
    dirty["montant"] = dirty["montant"].astype(object)
    dirty["ts"] = dirty["ts"].astype(str)
    dirty["id_transaction"] = "demo-" + dirty["id_transaction"].str[-12:]
    dirty.iloc[3, dirty.columns.get_loc("montant")] = -50
    dirty.iloc[8, dirty.columns.get_loc("montant")] = "abc"
    dirty.iloc[12, dirty.columns.get_loc("ts")] = "PAS_UNE_DATE"
    dirty.iloc[20, dirty.columns.get_loc("id_client")] = None
    dirty.iloc[25, dirty.columns.get_loc("ville")] = None
    pd.concat([dirty, dirty.iloc[[0, 1]]]).to_csv(SAMPLES / "exemple_avec_erreurs.csv", index=False)


if __name__ == "__main__":
    main()
