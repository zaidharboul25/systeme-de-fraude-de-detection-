"""Lecture et validation des transactions, partagées par le pipeline DVC et l'API."""

from __future__ import annotations

import io
import json
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED = ["id_transaction", "ts", "id_client", "id_commercant", "categorie", "montant", "canal", "pays"]
OPTIONAL = {"ville": "inconnue", "type_carte": "inconnue"}
COLUMNS = REQUIRED + list(OPTIONAL)
EXTENSIONS = (".csv", ".xlsx", ".jsonl")
MAX_TEXT = 64

KNOWN_VALUES = {
    "categorie": {
        "alimentation", "carburant", "electronique", "jeux_en_ligne", "restauration",
        "retrait_distributeur", "sante", "services", "vetements", "voyage",
    },
    "canal": {"carte_presente", "distributeur", "en_ligne", "mobile"},
    "type_carte": {"credit", "debit", "prepayee", "inconnue"},
}  # fmt: skip

UNKNOWN_COUNTRY = "INCONNU"

COUNTRY_ALIASES = {
    "ma": "MA",
    "mar": "MA",
    "maroc": "MA",
    "morocco": "MA",
    "royaume du maroc": "MA",
    "kingdom of morocco": "MA",
    "fr": "FR",
    "fra": "FR",
    "france": "FR",
    "es": "ES",
    "esp": "ES",
    "espagne": "ES",
    "spain": "ES",
    "tr": "TR",
    "tur": "TR",
    "turquie": "TR",
    "turkey": "TR",
    "turkiye": "TR",
    "ae": "AE",
    "are": "AE",
    "eau": "AE",
    "uae": "AE",
    "emirats arabes unis": "AE",
    "united arab emirates": "AE",
    "us": "US",
    "usa": "US",
    "etats unis": "US",
    "etats-unis": "US",
    "united states": "US",
    "united states of america": "US",
    "gb": "GB",
    "uk": "GB",
    "royaume uni": "GB",
    "royaume-uni": "GB",
    "united kingdom": "GB",
    "de": "DE",
    "allemagne": "DE",
    "germany": "DE",
    "it": "IT",
    "italie": "IT",
    "italy": "IT",
    "be": "BE",
    "belgique": "BE",
    "belgium": "BE",
    "nl": "NL",
    "pays bas": "NL",
    "pays-bas": "NL",
    "netherlands": "NL",
    "pt": "PT",
    "portugal": "PT",
    "ca": "CA",
    "canada": "CA",
    "ch": "CH",
    "suisse": "CH",
    "switzerland": "CH",
    "dz": "DZ",
    "algerie": "DZ",
    "algeria": "DZ",
    "tn": "TN",
    "tunisie": "TN",
    "tunisia": "TN",
    "sn": "SN",
    "senegal": "SN",
    "ci": "CI",
    "cote d'ivoire": "CI",
    "ivory coast": "CI",
    "sa": "SA",
    "arabie saoudite": "SA",
    "saudi arabia": "SA",
    "qa": "QA",
    "qatar": "QA",
    "eg": "EG",
    "egypte": "EG",
    "egypt": "EG",
    "cn": "CN",
    "chine": "CN",
    "china": "CN",
    "jp": "JP",
    "japon": "JP",
    "japan": "JP",
    "br": "BR",
    "bresil": "BR",
    "brazil": "BR",
    "mx": "MX",
    "mexique": "MX",
    "mexico": "MX",
}

KNOWN_COUNTRIES = set(COUNTRY_ALIASES.values())


def normalize_country(value: object) -> str:
    """Normalise un code ou nom de pays vers ISO alpha-2 ; retourne INCONNU sinon."""
    if value is None or pd.isna(value):
        return UNKNOWN_COUNTRY
    raw = str(value).strip()
    if not raw:
        return UNKNOWN_COUNTRY
    normalized = unicodedata.normalize("NFKD", raw)
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = " ".join(normalized.lower().split())
    if normalized in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[normalized]
    upper = normalized.upper()
    if upper in KNOWN_COUNTRIES:
        return upper
    return UNKNOWN_COUNTRY


class InvalidFile(ValueError):
    """Le fichier ne peut pas être exploité (format, colonnes, taille)."""


@dataclass
class ValidationReport:
    lignes_lues: int = 0
    lignes_valides: int = 0
    rejets: dict[str, int] = field(default_factory=dict)
    avertissements: dict[str, int] = field(default_factory=dict)
    exemples: list[dict] = field(default_factory=list)

    @property
    def lignes_rejetees(self) -> int:
        return self.lignes_lues - self.lignes_valides

    def as_dict(self) -> dict:
        return {
            "lignes_lues": self.lignes_lues,
            "lignes_valides": self.lignes_valides,
            "lignes_rejetees": self.lignes_rejetees,
            "rejets": self.rejets,
            "avertissements": self.avertissements,
            "exemples": self.exemples,
        }


def _read_jsonl(text: str) -> tuple[pd.DataFrame, int]:
    rows, malformed = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        if isinstance(row, dict):
            rows.append(row)
        else:
            malformed += 1
    return pd.DataFrame(rows), malformed


def read_file(content: bytes, filename: str, max_rows: int | None = None) -> tuple[pd.DataFrame, int]:
    """Retourne (données brutes, nombre de lignes illisibles)."""
    name = filename.lower()
    if not name.endswith(EXTENSIONS):
        raise InvalidFile(f"Format non pris en charge. Formats acceptés : {', '.join(EXTENSIONS)}.")
    if not content.strip():
        raise InvalidFile("Le fichier est vide.")
    malformed = 0
    try:
        if name.endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(content), dtype=str, engine="openpyxl")
        else:
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("cp1252")
            if name.endswith(".jsonl"):
                df, malformed = _read_jsonl(text)
            else:
                header = text.split("\n", 1)[0]
                sep = ";" if header.count(";") > header.count(",") else ","
                df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
    except Exception as exc:  # les lecteurs lèvent des types très variés sur un fichier corrompu
        raise InvalidFile("Le fichier est illisible ou corrompu.") from exc
    df.columns = [str(c).strip().lower() for c in df.columns]
    if df.empty:
        raise InvalidFile("Le fichier ne contient aucune transaction lisible.")
    if max_rows and len(df) > max_rows:
        raise InvalidFile(f"Le fichier dépasse la limite de {max_rows} lignes.")
    return df, malformed


def validate(df: pd.DataFrame, malformed: int = 0) -> tuple[pd.DataFrame, ValidationReport]:
    """Contrôle colonnes, types, valeurs manquantes et doublons ; chaque rejet garde un motif."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise InvalidFile(f"Colonnes obligatoires absentes : {', '.join(missing)}.")

    report = ValidationReport(lignes_lues=len(df) + malformed)
    if malformed:
        report.rejets["ligne_illisible"] = malformed

    out = df.reset_index(drop=True).copy()
    for col, default in OPTIONAL.items():
        if col not in out:
            out[col] = default
    for col in COLUMNS:
        if col not in ("ts", "montant"):
            out[col] = out[col].astype("string").str.strip().replace("", pd.NA)

    ts = pd.to_datetime(out["ts"], errors="coerce", utc=True, format="mixed").dt.tz_localize(None)
    montant = pd.to_numeric(out["montant"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    text_cols = [c for c in COLUMNS if c not in ("ts", "montant")]

    reason = pd.Series(pd.NA, index=out.index, dtype="string")

    def reject(mask: pd.Series, label: str) -> None:
        reason[mask.fillna(False).astype(bool) & reason.isna()] = label

    reject(out[[c for c in REQUIRED if c not in ("ts", "montant")]].isna().any(axis=1), "champ_obligatoire_manquant")
    reject(ts.isna(), "date_invalide")
    reject(montant.isna(), "montant_invalide")
    reject(montant <= 0, "montant_non_positif")
    too_long = pd.concat([out[c].str.len() > MAX_TEXT for c in text_cols], axis=1).any(axis=1)
    reject(too_long, "texte_trop_long")
    # Les doublons sont cherchés parmi les lignes encore valides, la première occurrence est gardée.
    ok = reason.isna()
    duplicated = pd.Series(False, index=out.index)
    duplicated[ok] = out.loc[ok, "id_transaction"].duplicated()
    reject(duplicated, "doublon")

    for label, count in reason.value_counts().items():
        report.rejets[str(label)] = int(count)
    for idx in reason[reason.notna()].index[:50]:
        report.exemples.append(
            {
                "ligne": int(idx) + 1,
                "motif": str(reason[idx]),
                "id_transaction": str(out.at[idx, "id_transaction"])[:MAX_TEXT],
            }
        )

    keep = reason.isna()
    extra = ["is_fraud"] if "is_fraud" in out else []
    clean = out.loc[keep, COLUMNS + extra].copy()
    clean["ts"] = ts[keep].astype("datetime64[ns]")
    clean["montant"] = montant[keep].astype(float).round(2)
    for col, default in OPTIONAL.items():
        absent = int(clean[col].isna().sum())
        if absent:
            report.avertissements[f"{col}_manquante"] = absent
            clean[col] = clean[col].fillna(default)
    for col, known in KNOWN_VALUES.items():
        clean[col] = clean[col].str.lower()
        unknown = int((~clean[col].isin(known)).sum())
        if unknown:
            report.avertissements[f"{col}_inconnue"] = unknown
    clean["pays"] = clean["pays"].map(normalize_country)
    unknown_pays = int((clean["pays"] == UNKNOWN_COUNTRY).sum())
    if unknown_pays:
        report.avertissements["pays_inconnu"] = unknown_pays
    for col in text_cols:
        clean[col] = clean[col].astype(object)
    report.lignes_valides = len(clean)
    return clean.reset_index(drop=True), report
