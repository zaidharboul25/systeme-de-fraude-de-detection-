"""Variables explicatives, calculées de façon identique à l'entraînement et en production.

Deux règles anti-fuite :
* les variables comportementales n'utilisent que les opérations STRICTEMENT antérieures du client ;
* l'écart entre la catégorie de la transaction et celle du commerçant est exclu : dans ce jeu
  synthétique il vaut 100 % de fraude, c'est un artefact du générateur (voir docs/EVALUATION.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.data.schema import UNKNOWN_COUNTRY, normalize_country

NUMERIC = [
    "log_montant", "ratio_montant_categorie", "ratio_montant_client",
    "heure_sin", "heure_cos", "est_nuit", "est_weekend",
    "hors_pays", "hors_ville_client",
    "log_minutes_depuis_precedente", "nb_10min", "nb_1h", "nb_24h", "log_montant_24h", "nb_historique",
    "age_client", "anciennete_jours",
]  # fmt: skip
CATEGORICAL = ["categorie", "canal", "pays", "type_carte", "segment"]
FEATURES = NUMERIC + CATEGORICAL

LABELS = {
    "log_montant": "Montant de l'opération",
    "ratio_montant_categorie": "Montant par rapport à la catégorie",
    "ratio_montant_client": "Montant par rapport aux habitudes du client",
    "heure_sin": "Heure de l'opération",
    "heure_cos": "Heure de l'opération",
    "est_nuit": "Opération nocturne (0 h à 5 h)",
    "est_weekend": "Opération le week-end",
    "hors_pays": "Opération hors du Maroc",
    "hors_ville_client": "Ville différente de celle du client",
    "log_minutes_depuis_precedente": "Délai depuis l'opération précédente",
    "nb_10min": "Opérations dans les 10 dernières minutes",
    "nb_1h": "Opérations dans la dernière heure",
    "nb_24h": "Opérations dans les dernières 24 h",
    "log_montant_24h": "Montant cumulé sur 24 h",
    "nb_historique": "Nombre d'opérations connues du client",
    "age_client": "Âge du client",
    "anciennete_jours": "Ancienneté du client",
    "categorie": "Catégorie de dépense",
    "canal": "Canal utilisé",
    "pays": "Pays de l'opération",
    "type_carte": "Type de carte",
    "segment": "Segment du client",
}

NO_PREVIOUS_MINUTES = 60 * 24 * 365
_SPAN = 10**11  # secondes : sépare les clients sur un même axe trié


def _behaviour(df: pd.DataFrame) -> pd.DataFrame:
    """Agrégats historiques par client, vectorisés par recherche dichotomique."""
    codes = pd.factorize(df["id_client"])[0].astype(np.int64)
    seconds = df["ts"].to_numpy("datetime64[s]").astype(np.int64)
    key = codes * _SPAN + seconds
    order = np.argsort(key, kind="stable")
    k, amount = key[order], df["montant"].to_numpy(float)[order]
    cum = np.concatenate([[0.0], np.cumsum(amount)])

    end = np.searchsorted(k, k, side="left")  # exclut la ligne courante et les ex aequo
    first = np.searchsorted(k, codes[order] * _SPAN, side="left")

    def start(window: int) -> np.ndarray:
        return np.maximum(np.searchsorted(k, k - window, side="left"), first)

    n_hist = end - first
    has_hist = n_hist > 0
    gap = np.full(len(k), float(NO_PREVIOUS_MINUTES))
    gap[has_hist] = (k[has_hist] - k[end[has_hist] - 1]) / 60
    mean = np.where(has_hist, (cum[end] - cum[first]) / np.maximum(n_hist, 1), amount)
    s24 = start(86_400)
    res = pd.DataFrame(
        {
            "ratio_montant_client": np.clip(amount / np.maximum(mean, 1.0), 0, 100),
            "log_minutes_depuis_precedente": np.log1p(np.minimum(gap, NO_PREVIOUS_MINUTES)),
            "nb_10min": end - start(600),
            "nb_1h": end - start(3_600),
            "nb_24h": end - s24,
            "log_montant_24h": np.log1p(np.maximum(cum[end] - cum[s24], 0)),
            "nb_historique": np.minimum(n_hist, 50),
        },
        index=df.index[order],
    )
    return res.reindex(df.index).astype(float)


def category_medians(df: pd.DataFrame) -> dict[str, float]:
    medians = df.groupby("categorie")["montant"].median().to_dict()
    medians["__defaut__"] = float(df["montant"].median())
    return {str(k): float(v) for k, v in medians.items()}


def build_features(
    transactions: pd.DataFrame,
    clients: pd.DataFrame,
    medians: dict[str, float],
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construit les variables de `transactions` ; `history` complète le passé des clients."""
    base = transactions.reset_index(drop=True)
    cols = ["id_transaction", "ts", "id_client", "montant"]
    if history is not None and len(history):
        past = history.loc[~history["id_transaction"].isin(base["id_transaction"]), cols]
        past = past[past["id_client"].isin(base["id_client"])]
        pool = pd.concat([base[cols], past], ignore_index=True)
    else:
        pool = base[cols]
    behaviour = _behaviour(pool).iloc[: len(base)]

    ref = clients.drop_duplicates("id_client").set_index("id_client")
    ville_client = base["id_client"].map(ref["ville"])
    inscription = pd.to_datetime(base["id_client"].map(ref["date_inscription"]))
    hour = base["ts"].dt.hour + base["ts"].dt.minute / 60
    median = base["categorie"].map(medians).astype(float).fillna(medians["__defaut__"])

    x = pd.DataFrame(index=base.index)
    x["log_montant"] = np.log1p(base["montant"])
    x["ratio_montant_categorie"] = np.clip(base["montant"] / median, 0, 200)
    x["heure_sin"] = np.sin(2 * np.pi * hour / 24)
    x["heure_cos"] = np.cos(2 * np.pi * hour / 24)
    x["est_nuit"] = (hour < 5).astype(float)
    x["est_weekend"] = (base["ts"].dt.dayofweek >= 5).astype(float)
    pays = base["pays"].map(normalize_country)
    known_country = pays != UNKNOWN_COUNTRY
    x["hors_pays"] = (known_country & (pays != "MA")).astype(float)
    known = ville_client.notna() & (base["ville"] != "inconnue")
    x["hors_ville_client"] = (known & (base["ville"] != ville_client)).astype(float)
    x["age_client"] = base["id_client"].map(ref["age"]).astype(float).fillna(40.0)
    x["anciennete_jours"] = (base["ts"] - inscription).dt.days.clip(lower=0).fillna(0).astype(float)
    x = x.join(behaviour)
    for col in ("categorie", "canal", "type_carte"):
        x[col] = base[col].astype(str)
    x["pays"] = pays.astype(str)
    x["segment"] = base["id_client"].map(ref["segment"]).astype(object).fillna("inconnu").astype(str)
    return x[FEATURES]
