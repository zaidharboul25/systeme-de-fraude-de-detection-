"""Vocabulaire, formats, styles et petits composants HTML."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

LEVELS = {"faible": "Faible", "moyen": "Moyen", "eleve": "Élevé", "critique": "Critique"}
LEVEL_COLORS = {"faible": "#98a2b3", "moyen": "#fbb315", "eleve": "#f18a59", "critique": "#dc3c3d"}
STATUSES = {"a_examiner": "À examiner", "confirmee": "Confirmée", "ecartee": "Écartée", "resolue": "Résolue"}
ROLES = {"analyste": "Analyste fraude", "superviseur": "Superviseur", "administrateur": "Administrateur"}
CATEGORIES = {
    "alimentation": "Alimentation", "carburant": "Carburant", "electronique": "Électronique", "jeux_en_ligne": "Jeux en ligne",
    "restauration": "Restauration", "retrait_distributeur": "Retrait au distributeur", "sante": "Santé",
    "services": "Services", "vetements": "Vêtements", "voyage": "Voyage",
}  # fmt: skip
CHANNELS = {
    "carte_presente": "Carte présente",
    "distributeur": "Distributeur",
    "en_ligne": "En ligne",
    "mobile": "Mobile",
}
COUNTRIES = {
    "MA": "Maroc",
    "FR": "France",
    "ES": "Espagne",
    "AE": "Émirats arabes unis",
    "TR": "Turquie",
    "US": "États-Unis",
}
CARDS = {"debit": "Débit", "credit": "Crédit", "prepayee": "Prépayée", "inconnue": "Inconnue"}
REASONS = {
    "ligne_illisible": "Ligne illisible", "champ_obligatoire_manquant": "Champ obligatoire manquant",
    "date_invalide": "Date invalide", "montant_invalide": "Montant invalide", "montant_non_positif": "Montant nul ou négatif",
    "texte_trop_long": "Texte trop long", "doublon": "Doublon dans le fichier", "deja_importee": "Transaction déjà importée",
    "ville_manquante": "Ville manquante", "type_carte_manquante": "Type de carte manquant",
    "categorie_inconnue": "Catégorie inconnue du modèle", "canal_inconnue": "Canal inconnu du modèle",
    "type_carte_inconnue": "Type de carte inconnu",
}  # fmt: skip
MODELS = {
    "logistic_regression": "Régression logistique",
    "random_forest": "Forêt aléatoire",
    "extra_trees": "Extra Trees",
    "gradient_boosting_histogramme": "Gradient boosting",
    "arbre_decision": "Arbre de décision",
    "reseau_neurones": "Réseau scikit-learn",
    "reseau_keras": "Réseau Keras",
    "vote_trois_modeles": "Vote des trois modèles",
    "k_plus_proches_voisins": "K plus proches voisins",
    "bayes_naif": "Bayes naïf",
    "xgboost_sans_ponderation": "XGBoost",
    "xgboost_pondere": "XGBoost pondéré",
    "xgboost_sous_echantillonnage": "XGBoost, sous-échantillonnage",
}


def label(mapping: dict, key) -> str:
    return mapping.get(key, str(key).replace("_", " ").capitalize())


def number(value, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def percent(value, digits: int = 0) -> str:
    return f"{number(100 * value, digits)}\u00a0%"


def compact(value: float) -> str:
    if abs(value) >= 1e6:
        return f"{number(value / 1e6, 2)}\u00a0M"
    return number(value)


def when(value, hour: bool = True) -> str:
    return pd.Timestamp(value).strftime("%d/%m/%Y à %H:%M" if hour else "%d/%m/%Y")


CSS = """
<style>
.block-container {padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1360px;}
[data-testid="stMetricValue"], .tile b, .num {font-variant-numeric: tabular-nums;}
[class*="st-key-card-"] {background: #fff;}
[data-testid="stSidebarHeader"] {height: auto; padding-top: 1.4rem; align-items: flex-start;}
[data-testid="stSidebarHeader"]::before {content: "Vigie Fraude"; color: #fff; font-size: 1.35rem; font-weight: 600; white-space: nowrap;}
[data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"] {display: none;}
.lead {color: #5a6778; margin: -.6rem 0 .4rem; max-width: 72ch;}
.tiles {display: grid; grid-template-columns: repeat(auto-fit, minmax(148px, 1fr)); gap: 12px;}
.tile {background: #fff; border: 1px solid #dbe1ea; border-radius: 10px; padding: 14px 18px 15px;}
.tile span {display: block; font-size: .86rem; color: #5a6778;}
.tile b {display: block; font-size: 1.55rem; font-weight: 600; line-height: 1.3; white-space: nowrap; color: #14273f;}
.tile small {display: block; color: #5a6778; font-size: .82rem; line-height: 1.35; margin-top: 2px;}
.pill {display: inline-flex; align-items: center; gap: 7px; padding: 2px 11px 2px 9px; border-radius: 99px;
  border: 1px solid #dbe1ea; background: #fff; font-size: .84rem; font-weight: 500; color: #1b2636; white-space: nowrap;}
.pill i {width: 9px; height: 9px; border-radius: 50%;}
.strip {display: flex; gap: 2px; height: 14px; margin: 4px 0 12px;}
.strip div {min-width: 4px;} .strip div:first-child {border-radius: 4px 0 0 4px;} .strip div:last-child {border-radius: 0 4px 4px 0;}
.legend {display: grid; grid-template-columns: 1fr auto auto; gap: 7px 16px; font-size: .92rem;}
.legend i {display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 9px;}
.legend .num {text-align: right;} .muted {color: #5a6778;}
.case {display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;}
.case h3 {margin: 6px 0 2px; font-size: 1.5rem; font-weight: 600; color: #14273f; padding: 0;}
.score {text-align: right; line-height: 1;} .score b {font-size: 2.6rem; font-weight: 600; color: #14273f;}
.score span {font-size: .84rem; color: #5a6778; white-space: nowrap;}
.facts {display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px 18px; margin-top: 4px;}
.facts dt {font-size: .8rem; color: #5a6778;} .facts dd {margin: 0; font-weight: 500; overflow-wrap: anywhere;}
.meter {margin: 2px 0 12px;} .meter p {display: flex; justify-content: space-between; margin: 0 0 5px; font-size: .92rem;}
.meter .track {height: 8px; border-radius: 4px; background: #e6ebf2;} .meter .fill {height: 8px; border-radius: 4px;}
.meter small {color: #5a6778;}
.log {border-left: 2px solid #dbe1ea; padding: 0 0 12px 14px; margin-left: 4px; font-size: .92rem;}
.log p {margin: 2px 0 0;}
.flow {display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 24px; list-style: none; margin: 4px 0 18px !important; padding: 0 !important;}
.flow li {position: relative; background: #fff; border: 1px solid #dbe1ea; border-radius: 10px; padding: 12px 11px; margin: 0; min-width: 0;
  display: flex; flex-direction: column;}
.flow li:not(:last-child)::after {content: "→"; position: absolute; right: -22px; top: 50%; transform: translateY(-50%);
  color: #5a6778; font-size: 1.15rem;}
.flow .n {font-size: .8rem; color: #5a6778;} .flow h4 {margin: 0 0 6px; padding: 0; font-size: .92rem; font-weight: 600; color: #14273f;}
.flow b {font-size: 1.2rem; font-weight: 600; color: #14273f; white-space: nowrap;}
.flow p {margin: 2px 0 10px; font-size: .84rem; line-height: 1.35; color: #5a6778; flex: 1;}
.flow code {font-size: .76rem; color: #1b4f8f; background: #eaf2fc; border-radius: 5px; padding: 3px 7px; align-self: flex-start; white-space: normal;}
@media (max-width: 1250px) {.flow {grid-template-columns: repeat(4, 1fr);} .flow li:nth-child(4)::after {content: none;}}
@media (max-width: 700px) {.flow {grid-template-columns: 1fr; gap: 24px;} .flow li:not(:last-child)::after {content: "↓"; right: 50%; top: auto; bottom: -25px; transform: none;}}
.panel {background: #14273f; color: #dfe7f1; border-radius: 14px; padding: 44px 42px; min-height: 74vh;
  display: flex; flex-direction: column; justify-content: space-between;}
.panel h1 {color: #fff; font-size: 2.3rem; line-height: 1.15; font-weight: 600; margin: 0 0 14px; padding: 0; text-wrap: balance;}
.panel p {max-width: 44ch; line-height: 1.55; margin: 0;} .panel .rows {display: grid; gap: 9px;}
.panel .rows div {display: grid; grid-template-columns: 84px 1fr 40px; gap: 12px; align-items: center; font-size: .9rem;}
.panel .rows u {display: block; height: 10px; border-radius: 0 4px 4px 0;}
.panel small {color: #a9bbd1; display: block; margin-top: 12px;}
@media (max-width: 700px) {.facts {grid-template-columns: repeat(2, 1fr);} .panel {min-height: 0; padding: 28px; gap: 28px;}}
</style>
"""


def header(title: str, lead: str) -> None:
    st.title(title, anchor=False)
    st.html(f'<p class="lead">{escape(lead)}</p>')


def tiles(items: list[tuple[str, str, str]]) -> None:
    st.html(
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><span>{escape(a)}</span><b>{escape(b)}</b><small>{escape(c)}</small></div>' for a, b, c in items
        )
        + "</div>"
    )


def pill(text: str, color: str) -> str:
    return f'<span class="pill"><i style="background:{color}"></i>{escape(text)}</span>'


def meter(title: str, value: float, color: str, help_text: str) -> str:
    return (
        f'<div class="meter"><p><span>{escape(title)}</span><b class="num">{percent(value, 1)}</b></p>'
        f'<div class="track"><div class="fill" style="width:{max(100 * value, 1):.1f}%;background:{color}"></div></div>'
        f"<small>{escape(help_text)}</small></div>"
    )


def progress(value: float, text: str) -> None:
    st.html(
        f'<div class="meter"><p>{escape(text)}</p><div class="track"><div class="fill" '
        f'style="width:{100 * value:.1f}%;background:#2370cd"></div></div></div>'
    )


def level_strip(counts: dict[str, int]) -> None:
    """Répartition des alertes par niveau : barre proportionnelle et légende chiffrée."""
    shown = {k: counts.get(k, 0) for k in ("critique", "eleve", "moyen")}
    total = sum(shown.values()) or 1
    bar = "".join(f'<div style="flex:{v};background:{LEVEL_COLORS[k]}"></div>' for k, v in shown.items() if v)
    rows = "".join(
        f'<span><i style="background:{LEVEL_COLORS[k]}"></i>{LEVELS[k]}</span><b class="num">{number(v)}</b>'
        f'<span class="num muted">{percent(v / total)}</span>'
        for k, v in shown.items()
    )
    st.html(f'<div class="strip">{bar}</div><div class="legend">{rows}</div>')
