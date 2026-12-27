"""Étape 2 bis : génération de nouvelles données d'entraînement.

Règles :
* les lois (montants, heures, canaux, pays) sont estimées sur janvier-avril d'origine uniquement :
  ni mai (réglage) ni juin (test) ne sont regardés ;
* les clients générés sont nouveaux (identifiants « G… ») : aucun client d'origine n'est modifié ;
* la catégorie est toujours celle du commerçant et les secondes sont quelconques, pour ne pas
  reproduire les artefacts du jeu d'origine (voir docs/EVALUATION.md).

Comportements : cinq fraudes déjà présentes dans le jeu d'origine, plus deux situations nouvelles,
le voyage légitime cohérent et la prise de contrôle de compte.
"""

import json
import uuid

import numpy as np
import pandas as pd

from fraud_detection.config import PROCESSED, RAW, REPORTS, SYNTHETIC, load_params

START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-07-01")
COLUMNS = ["id_transaction", "ts", "id_client", "id_commercant", "categorie", "montant", "canal", "ville", "pays", "type_carte"]


class Generator:
    def __init__(self, reference: pd.DataFrame, clients: pd.DataFrame, merchants: pd.DataFrame, cfg: dict, seed: int, prefix="G"):
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.prefix = prefix
        self.reference_clients = clients
        legit = reference[reference["is_fraud"] == 0]
        self.legit = legit
        self.categories = legit["categorie"].value_counts(normalize=True)
        logs = np.log(legit["montant"]).groupby(legit["categorie"])
        self.log_mean, self.log_std = logs.mean(), logs.std()
        self.channels = pd.crosstab(legit["categorie"], legit["canal"], normalize="index")
        self.hours = legit["ts"].dt.hour.value_counts(normalize=True).sort_index()
        self.countries = legit.loc[legit["pays"] != "MA", "pays"].value_counts(normalize=True)
        self.cards = legit["type_carte"].value_counts(normalize=True)
        self.cities = clients["ville"].value_counts(normalize=True)
        self.p_home = float((legit["ville"] == legit["id_client"].map(clients.set_index("id_client")["ville"])).mean())
        days = (reference["ts"].max() - reference["ts"].min()).days + 1
        self.daily_rate = len(legit) / legit["id_client"].nunique() / days
        self.p_foreign = float((legit["pays"] != "MA").mean())
        self.merchants = {k: v["id_commercant"].to_numpy() for k, v in merchants.groupby("categorie")}

    def pick(self, dist: pd.Series, n: int) -> np.ndarray:
        return self.rng.choice(dist.index.to_numpy(), size=n, p=dist.to_numpy() / dist.sum())

    def times(self, n: int) -> pd.DatetimeIndex:
        days = self.rng.integers(0, (END - START).days, n)
        seconds = self.pick(self.hours, n) * 3600 + self.rng.integers(0, 3600, n)
        return START + pd.to_timedelta(days, "D") + pd.to_timedelta(seconds, "s")

    def amounts(self, categories: np.ndarray) -> np.ndarray:
        mean, std = self.log_mean[categories].to_numpy(), self.log_std[categories].to_numpy()
        return np.exp(self.rng.normal(mean, std))

    def new_clients(self, n: int) -> pd.DataFrame:
        sample = self.reference_clients.sample(n, replace=True, random_state=int(self.rng.integers(1 << 31)))
        sample = sample.reset_index(drop=True)
        sample["id_client"] = [f"{self.prefix}{i:06d}" for i in range(1, n + 1)]
        sample["age"] = np.clip(sample["age"] + self.rng.integers(-3, 4, n), 18, 90)
        sample["date_inscription"] = sample["date_inscription"] + pd.to_timedelta(self.rng.integers(-60, 61, n), "D")
        sample["date_inscription"] = sample["date_inscription"].clip(upper=pd.Timestamp("2025-12-31"))
        return sample

    def legitimate(self, clients: pd.DataFrame) -> pd.DataFrame:
        counts = self.rng.poisson(self.daily_rate * (END - START).days, len(clients))
        idx = np.repeat(np.arange(len(clients)), counts)
        n = len(idx)
        cat = self.pick(self.categories, n)
        channel = np.empty(n, dtype=object)
        for c in np.unique(cat):
            mask = cat == c
            channel[mask] = self.pick(self.channels.loc[c], int(mask.sum()))
        away = self.rng.random(n) > self.p_home / (1 - self.p_foreign) if self.p_home < 1 - self.p_foreign else np.zeros(n, bool)
        foreign = self.rng.random(n) < self.p_foreign * (1 - self.cfg["part_voyages"])
        away |= foreign
        home = clients["ville"].to_numpy()[idx]
        return pd.DataFrame(
            {
                "ts": self.times(n),
                "id_client": clients["id_client"].to_numpy()[idx],
                "categorie": cat,
                "montant": self.amounts(cat),
                "canal": channel,
                "ville": np.where(away, self.pick(self.cities, n), home),
                "pays": np.where(foreign, self.pick(self.countries, n), "MA"),
                "type_carte": self.pick(self.cards, n),
                "scenario": "habituel",
            }
        )

    def rows(self, client, ts, cats, amounts, channels, cities, countries, scenario) -> pd.DataFrame:
        n = len(ts)
        return pd.DataFrame(
            {
                "ts": ts, "id_client": client["id_client"], "categorie": cats, "montant": amounts, "canal": channels,
                "ville": cities, "pays": countries, "type_carte": self.pick(self.cards, n), "scenario": scenario,
            }
        )  # fmt: skip

    def start(self, low: int, high: int) -> pd.Timestamp:
        seconds = int(self.rng.integers(low * 3600, high * 3600))
        return START + pd.Timedelta(days=int(self.rng.integers(0, (END - START).days - 10)), seconds=seconds)

    # --- Situation légitime nouvelle -------------------------------------------------------------
    def voyage(self, client) -> pd.DataFrame:
        """Séjour cohérent : un seul pays, plusieurs achats de jour étalés sur 3 à 9 jours."""
        n = int(self.rng.integers(4, 11))
        first = self.start(0, 1).normalize()
        days = np.sort(self.rng.integers(0, int(self.rng.integers(3, 10)), n))
        ts = first + pd.to_timedelta(days, "D") + pd.to_timedelta(self.rng.integers(8 * 3600, 23 * 3600, n), "s")
        cats = self.rng.choice(["restauration", "voyage", "vetements", "alimentation", "services", "retrait_distributeur"], n)
        channel = np.where(cats == "retrait_distributeur", "distributeur", self.rng.choice(["carte_presente", "mobile"], n))
        city, country = self.pick(self.cities, 1)[0], self.pick(self.countries, 1)[0]
        return self.rows(client, ts, cats, self.amounts(cats), channel, city, country, "voyage_legitime")

    # --- Fraudes ---------------------------------------------------------------------------------
    def other_city(self, client) -> str:
        cities = self.cities.drop(client["ville"])
        return self.pick(cities, 1)[0]

    def test_carte(self, client) -> pd.DataFrame:
        n = int(self.rng.integers(5, 13))
        ts = self.start(8, 23) + pd.to_timedelta(np.cumsum(self.rng.integers(10, 75, n)), "s")
        cats = self.pick(self.categories.drop("retrait_distributeur"), n)
        countries = np.where(self.rng.random(n) < 0.1, self.pick(self.countries, n), "MA")
        return self.rows(
            client, ts, cats, self.rng.uniform(1, 28, n), "en_ligne", self.pick(self.cities, n), countries, "test_carte"
        )

    def nuit_en_ligne(self, client) -> pd.DataFrame:
        cats = self.rng.choice(["jeux_en_ligne", "electronique", "voyage"], 1)
        amount = np.exp(self.rng.normal(5.2, 1.2, 1))
        country = "MA" if self.rng.random() < 0.85 else self.pick(self.countries, 1)[0]
        return self.rows(client, [self.start(0, 5)], cats, amount, "en_ligne", client["ville"], country, "nuit_en_ligne")

    def montant_anormal(self, client) -> pd.DataFrame:
        cats = self.pick(self.categories.drop("retrait_distributeur"), 1)
        amount = self.amounts(cats) * self.rng.uniform(8, 25, 1)
        channel = self.pick(self.legit["canal"].value_counts(normalize=True), 1)
        return self.rows(
            client, [self.start(7, 23)], cats, np.clip(amount, 300, 9000), channel, client["ville"], "MA", "montant_anormal"
        )

    def retrait_hors_zone(self, client) -> pd.DataFrame:
        amount = np.exp(self.rng.normal(6.9, 0.8, 1))
        city = self.other_city(client)
        return self.rows(
            client, [self.start(7, 23)], "retrait_distributeur", amount, "distributeur", city, "MA", "retrait_hors_zone"
        )

    def etranger_soudain(self, client) -> pd.DataFrame:
        cats = self.pick(self.categories, 1)
        country, city = self.pick(self.countries, 1)[0], self.other_city(client)
        channel = self.pick(self.channels.loc[cats[0]], 1)
        return self.rows(client, [self.start(6, 24)], cats, self.amounts(cats), channel, city, country, "etranger_soudain")

    def prise_de_controle(self, client) -> pd.DataFrame:
        """Nouveau scénario : montants croissants en ligne, en une à trois heures."""
        n = int(self.rng.integers(3, 6))
        ts = self.start(0, 24) + pd.to_timedelta(np.cumsum(self.rng.integers(8 * 60, 50 * 60, n)), "s")
        amounts = self.rng.uniform(60, 250) * np.cumprod(self.rng.uniform(1.6, 3.0, n))
        cats = self.rng.choice(["electronique", "jeux_en_ligne", "voyage", "vetements"], n)
        channel = self.rng.choice(["en_ligne", "mobile"], n)
        return self.rows(
            client, ts, cats, np.minimum(amounts, 12000), channel, self.other_city(client), "MA", "prise_de_controle"
        )

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        clients = self.new_clients(self.cfg["clients"])
        parts = [self.legitimate(clients).assign(is_fraud=0)]
        n_foreign = len(parts[0]) * self.p_foreign * self.cfg["part_voyages"]
        records = clients.to_dict("records")

        def draw(n: int) -> list[dict]:
            return [records[i] for i in self.rng.choice(len(records), n, replace=False)]

        parts += [self.voyage(c).assign(is_fraud=0) for c in draw(int(n_foreign / 7))]
        for name, per_1000 in self.cfg["fraudes_pour_1000_clients"].items():
            incidents = draw(int(round(per_1000 * len(clients) / 1000)))
            parts += [getattr(self, name)(c).assign(is_fraud=1) for c in incidents]

        tx = pd.concat(parts, ignore_index=True)
        tx = tx[tx["ts"] < END].sort_values("ts", kind="stable").reset_index(drop=True)
        tx["ts"] = tx["ts"].astype("datetime64[s]")
        tx["montant"] = tx["montant"].clip(lower=1).round(2)
        tx["id_commercant"] = ""
        for category, index in tx.groupby("categorie").groups.items():
            tx.loc[index, "id_commercant"] = self.rng.choice(self.merchants[category], len(index))
        tx["id_transaction"] = [str(uuid.UUID(bytes=self.rng.bytes(16))) for _ in range(len(tx))]
        return tx[[*COLUMNS, "is_fraud", "scenario"]], clients


def main() -> None:
    params = load_params()
    train_end = pd.Timestamp(params["split"]["train_end"])
    reference = pd.read_parquet(PROCESSED / "transactions.parquet")
    reference = reference[reference["ts"] < train_end]
    clients = pd.read_parquet(PROCESSED / "clients.parquet")
    merchants = pd.read_csv(RAW / "commercants.csv").drop_duplicates("id_commercant")
    cfg = params["generation"]

    SYNTHETIC.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    # Clients et graines distincts : aucun client du test n'apparaît dans l'apprentissage.
    for name, prefix, size, seed in [
        ("apprentissage", "G", cfg["clients"], cfg["seed"]),
        ("test", "T", cfg["clients_test"], cfg["seed"] + 1),
    ]:
        tx, new_clients = Generator(reference, clients, merchants, cfg | {"clients": size}, seed, prefix).run()
        if name == "apprentissage":
            tx = tx[tx["ts"] < train_end]
        tx.to_csv(SYNTHETIC / f"transactions_{name}.csv", index=False)
        new_clients.to_csv(SYNTHETIC / f"clients_{name}.csv", index=False)
        summary[name] = {
            "clients": len(new_clients),
            "transactions": len(tx),
            "fraudes": int(tx["is_fraud"].sum()),
            "taux_fraude": round(float(tx["is_fraud"].mean()), 5),
            "transactions_par_scenario": tx["scenario"].value_counts().to_dict(),
        }
    (REPORTS / "generation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
