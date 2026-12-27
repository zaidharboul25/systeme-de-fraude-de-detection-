"""Étape 1 : validation et nettoyage des sources, avec rapport de qualité."""

import json

import pandas as pd

from fraud_detection.config import PROCESSED, RAW, REPORTS
from fraud_detection.data.schema import read_file, validate


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    quality = {}

    raw, malformed = read_file((RAW / "transactions_50000.csv").read_bytes(), "transactions_50000.csv")
    clean, report = validate(raw, malformed)
    clean["is_fraud"] = clean["is_fraud"].astype(int)
    clean = clean.sort_values("ts", kind="stable").reset_index(drop=True)
    clean.to_parquet(PROCESSED / "transactions.parquet", index=False)
    quality["transactions_50000.csv"] = report.as_dict() | {"taux_fraude": round(float(clean["is_fraud"].mean()), 5)}

    # Flux bruité : sert à éprouver la validation, pas à mesurer le modèle.
    raw, malformed = read_file((RAW / "transactions_sale.jsonl").read_bytes(), "transactions_sale.jsonl")
    noisy, report = validate(raw, malformed)
    overlap = float(noisy["id_transaction"].isin(clean["id_transaction"]).mean())
    quality["transactions_sale.jsonl"] = report.as_dict() | {"part_deja_presente_dans_le_jeu_principal": round(overlap, 4)}

    clients = pd.read_csv(RAW / "clients.csv", parse_dates=["date_inscription"]).drop_duplicates("id_client")
    clients.to_parquet(PROCESSED / "clients.parquet", index=False)

    for item in quality.values():
        item["exemples"] = item["exemples"][:5]
    (REPORTS / "qualite_donnees.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: (v["lignes_lues"], v["lignes_valides"], v["rejets"]) for k, v in quality.items()})


if __name__ == "__main__":
    main()
