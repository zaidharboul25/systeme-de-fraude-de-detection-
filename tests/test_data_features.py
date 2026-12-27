import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_transactions

from fraud_detection.data.schema import InvalidFile, read_file, validate
from fraud_detection.features.build import FEATURES, build_features, category_medians


def test_valid_file_is_kept_whole():
    df, bad = read_file(make_transactions(50).to_csv(index=False).encode(), "a.csv")
    clean, report = validate(df, bad)
    assert len(clean) == report.lignes_valides == 50
    assert report.rejets == {}


def test_each_defect_has_its_reason():
    df = make_transactions(10).astype({"montant": object, "ts": str})
    df.loc[0, "montant"] = -5
    df.loc[1, "montant"] = "abc"
    df.loc[2, "ts"] = "NOT_A_TIMESTAMP"
    df.loc[3, "id_client"] = None
    df.loc[4, "ville"] = None
    df = pd.concat([df, df.iloc[[9]]])
    clean, report = validate(df)
    assert report.rejets == {
        "montant_non_positif": 1,
        "montant_invalide": 1,
        "date_invalide": 1,
        "champ_obligatoire_manquant": 1,
        "doublon": 1,
    }
    assert report.avertissements == {"ville_manquante": 1}
    assert len(clean) == 6


def test_valid_row_survives_an_invalid_duplicate():
    df = make_transactions(2)
    df["id_transaction"] = "meme"
    df.loc[0, "montant"] = -1
    clean, _ = validate(df)
    assert len(clean) == 1


def test_missing_column_is_refused():
    with pytest.raises(InvalidFile, match="montant"):
        validate(make_transactions(5).drop(columns="montant"))


@pytest.mark.parametrize(
    ("content", "name"), [(b"", "a.csv"), (b"x", "a.exe"), (b"pas un classeur", "a.xlsx"), (b"{", "a.jsonl")]
)
def test_unusable_files_are_refused(content, name):
    with pytest.raises(InvalidFile):
        read_file(content, name)


def test_jsonl_counts_malformed_lines():
    row = json.loads(make_transactions(1).to_json(orient="records", date_format="iso"))[0]
    df, bad = read_file((json.dumps(row) + "\n{casse\n").encode(), "a.jsonl")
    assert (len(df), bad) == (1, 1)


def test_xlsx_and_semicolon_csv(tmp_path):
    df = make_transactions(5)
    df.to_excel(tmp_path / "a.xlsx", index=False)
    for content, name in [
        ((tmp_path / "a.xlsx").read_bytes(), "a.xlsx"),
        (df.to_csv(index=False, sep=";").encode("cp1252"), "a.csv"),
    ]:
        clean, _ = validate(*read_file(content, name))
        assert len(clean) == 5
        assert set(clean["ville"]) <= {"Rabat", "Fès"}


def _naive_behaviour(df: pd.DataFrame, i: int) -> dict:
    row = df.iloc[i]
    past = df[(df["id_client"] == row["id_client"]) & (df["ts"] < row["ts"])]
    age = (row["ts"] - past["ts"]).dt.total_seconds()
    return {
        "nb_10min": (age <= 600).sum(),
        "nb_1h": (age <= 3600).sum(),
        "nb_24h": (age <= 86_400).sum(),
        "nb_historique": min(len(past), 50),
        "log_montant_24h": np.log1p(past.loc[age <= 86_400, "montant"].sum()),
        "ratio_montant_client": min(row["montant"] / max(past["montant"].mean(), 1), 100) if len(past) else 1.0,
    }


def test_behaviour_matches_naive_computation(clients):
    df = make_transactions(600, days=3)
    df["id_client"] = [f"C{i % 12 + 1:06d}" for i in range(len(df))]
    x = build_features(df, clients, category_medians(df))
    for i in range(0, 600, 23):
        for name, expected in _naive_behaviour(df, i).items():
            assert x.at[i, name] == pytest.approx(expected), (i, name)


def test_future_operations_never_change_the_past(clients):
    df = make_transactions(800)
    medians = category_medians(df)
    full = build_features(df, clients, medians).iloc[:400]
    alone = build_features(df.iloc[:400], clients, medians)
    pd.testing.assert_frame_equal(full, alone)


def test_history_gives_same_features_as_full_computation(clients):
    """Parité entraînement/production : un lot + son passé = le calcul sur l'ensemble."""
    df = make_transactions(800)
    medians = category_medians(df)
    full = build_features(df, clients, medians).iloc[500:].reset_index(drop=True)
    served = build_features(df.iloc[500:], clients, medians, history=df.iloc[:500])
    pd.testing.assert_frame_equal(full, served)


def test_unknown_client_and_artefact_are_handled(clients):
    df = make_transactions(5)
    df["id_client"] = "INCONNU"
    x = build_features(df, clients, category_medians(df))
    assert x.notna().all().all()
    assert not any("commercant" in f for f in FEATURES)


@pytest.mark.parametrize("raw_country", ["MAROC", "Maroc", "Morocco", "MA", "  ma  "])
def test_morocco_variants_normalize_to_ma(clients, raw_country):
    df = make_transactions(2)
    df["pays"] = raw_country
    clean, report = validate(df)
    assert list(clean["pays"]) == ["MA", "MA"]
    assert "pays_inconnu" not in report.avertissements
    x = build_features(clean, clients, category_medians(clean))
    assert (x["pays"] == "MA").all()
    assert (x["hors_pays"] == 0.0).all()


def test_foreign_and_unknown_countries(clients):
    df = make_transactions(4)
    df["pays"] = ["France", "FR", "ZZ", "ATLANTIS"]
    clean, report = validate(df)
    assert list(clean["pays"]) == ["FR", "FR", "INCONNU", "INCONNU"]
    assert report.avertissements.get("pays_inconnu") == 2
    x = build_features(clean, clients, category_medians(clean))
    assert list(x["hors_pays"]) == [1.0, 1.0, 0.0, 0.0]


def test_csv_and_xlsx_preserve_leading_zero_identifiers(tmp_path):
    csv_text = (
        "id_transaction,ts,id_client,id_commercant,categorie,montant,canal,pays,ville,type_carte\n"
        "007,2026-01-01T10:00:00Z,00042,0099,alimentation,120.5,en_ligne,MA,Rabat,debit\n"
        "008,2026-01-01T11:00:00Z,00043,0100,alimentation,85.0,en_ligne,MA,,debit\n"
    )
    raw, bad = read_file(csv_text.encode("utf-8"), "ids.csv")
    clean, report = validate(raw, bad)
    assert report.rejets == {}
    assert list(clean["id_transaction"]) == ["007", "008"]
    assert list(clean["id_client"]) == ["00042", "00043"]
    assert list(clean["id_commercant"]) == ["0099", "0100"]
    assert list(clean["pays"]) == ["MA", "MA"]

    # Vérifie que des valeurs numériques avec zéros initiaux ne deviennent pas 7.0
    csv_with_na = (
        "id_transaction,ts,id_client,id_commercant,categorie,montant,canal,pays\n"
        "007,2026-01-01T10:00:00Z,007,007,alimentation,10,en_ligne,007\n"
        "008,2026-01-01T11:00:00Z,,008,alimentation,10,en_ligne,MA\n"
    )
    raw_na, bad_na = read_file(csv_with_na.encode("utf-8"), "ids_na.csv")
    assert raw_na.loc[0, "id_transaction"] == "007"
    assert raw_na.loc[0, "id_client"] == "007"
    assert raw_na.loc[0, "id_commercant"] == "007"
    assert raw_na.loc[0, "pays"] == "007"
