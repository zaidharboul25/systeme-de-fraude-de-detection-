"""Pipeline du système : schéma alimenté par l'état réel, exécution en direct et traçabilité DVC."""

import time
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui import charts, client
from ui import theme as t

t.header("Pipeline", "Le trajet complet d'une transaction, de la donnée brute à la décision de l'analyste.")
data = client.fetch("/pipeline")
train, prod, active = data["entrainement"], data["production"], data["actif"]
NAMES = {**t.MODELS, "xgboost_sans_ponderation": "XGBoost"}
COLORS = {"xgboost_sans_ponderation": "#257de0", "random_forest": "#158a6a", "reseau_keras": "#8a5cd6"}


def value(x, digits: int = 0) -> str:
    return "–" if x is None else t.number(x, digits)


def flow(steps: list[tuple]) -> str:
    """Cartes reliées par des flèches : (titre, chiffre, explication, technologie)."""
    cards = []
    for i, (title, figure, text, tool) in enumerate(steps, 1):
        cards.append(
            f'<li><span class="n">{i}</span><h4>{escape(title)}</h4><b class="num">{escape(figure)}</b>'
            f"<p>{escape(text)}</p><code>{escape(tool)}</code></li>"
        )
    return '<ol class="flow">' + "".join(cards) + "</ol>"


view, live, proof = st.tabs(["Schéma du système", "Démonstration en direct", "Traçabilité"])

# --- Schéma ---------------------------------------------------------------------------------------
with view:
    st.subheader("1. Entraînement", anchor=False)
    st.caption("Exécuté par DVC. Les chiffres viennent du dernier entraînement.")
    quality, generated = train["qualite"], train["generation"]
    registry = train["registre"]
    st.html(
        flow(
            [
                ("Données brutes", value(quality.get("lignes_lues")), "transactions sur six mois", "CSV, DVC"),
                ("Validation", value(quality.get("lignes_valides")), "lignes conservées après contrôle", "Pandas"),
                ("Génération", value(generated.get("transactions")), "transactions ajoutées, poids réduit", "NumPy"),
                ("Variables", "22", "montant, rythme, lieu, client", "Pandas"),
                ("Entraînement", value(train["candidats"]), "modèles comparés dans le temps", "XGBoost, scikit-learn, Keras"),
                ("Évaluation", value(train["pr_auc"], 2), f"PR-AUC sur {value(train['transactions_test'])} transactions", "juin 2026"),
                (
                    "Registre", f"v{registry['numero']}" if registry else "–",
                    "promu champion" if registry.get("champion") else "enregistré, non promu", "MLflow",
                ),
            ]
        )
    )  # fmt: skip
    st.subheader("2. Production", anchor=False)
    st.caption("Exécuté par l'API à chaque lot importé. Les chiffres viennent de la base de données.")
    st.html(
        flow(
            [
                ("Import", value(prod["lots"]), "lots reçus par l'interface", "Streamlit, FastAPI"),
                ("Contrôle", value(prod["transactions"]), "transactions valides enregistrées", "Pandas, PostgreSQL"),
                ("Variables", "22", "calculées avec le passé du client", "même code qu'à l'entraînement"),
                ("Modèles", value(len(active["poids_modeles"])), "avis combinés par vote pondéré", "XGBoost, forêt, Keras"),
                ("Score", t.percent(active["alpha"]), f"probabilité, et {t.percent(active['beta'])} d'anomalie", "Isolation Forest"),
                ("Alertes", value(prod["alertes"]), "créées avec leurs facteurs", "valeurs de Shapley"),
                ("Décision", value(prod["decidees"]), "alertes tranchées par un humain", "journal d'audit"),
            ]
        )
    )  # fmt: skip

    a, b = st.columns([1.15, 1], gap="medium")
    with a.container(border=True, key="card-9-1", height="stretch"):
        st.subheader("Le vote des modèles", anchor=False)
        weights = active["poids_modeles"]
        if len(weights) > 1:
            bar = "".join(f'<div style="flex:{w};background:{COLORS.get(k, "#667085")}"></div>' for k, w in weights.items())
            keys = "".join(
                f'<span><i style="background:{COLORS.get(k, "#667085")}"></i>{escape(t.label(NAMES, k))}</span>'
                f'<b class="num">{t.percent(w)}</b><span></span>'
                for k, w in weights.items()
            )
            st.html(f'<div class="strip">{bar}</div><div class="legend">{keys}</div>')
        else:
            st.write(f"La version active utilise un seul modèle : **{t.label(NAMES, active['modele'])}**.")
        if train["modeles"]:
            rows = [
                {"Modèle": t.label(NAMES, k), "PR-AUC": m["pr_auc"], "Précision du top 100": 100 * m["precision_top_100"]}
                for k, m in train["modeles"].items()
            ]
            if len(rows) > 1:
                rows.append(
                    {
                        "Modèle": "Score final",
                        "PR-AUC": train["pr_auc"],
                        "Précision du top 100": 100 * (train["precision_top_100"] or 0),
                    }
                )
            st.dataframe(
                pd.DataFrame(rows), hide_index=True, width="stretch",
                column_config={
                    "PR-AUC": st.column_config.NumberColumn(format="%.3f"),
                    "Précision du top 100": st.column_config.NumberColumn(format="%.0f %%"),
                },
            )  # fmt: skip
            st.caption(f"Mesuré sur juin 2026, version {train['version']}.")
    with b.container(border=True, key="card-9-2", height="stretch"):
        st.subheader("Apprentissage du réseau Keras", anchor=False)
        history = train["historique_keras"]
        if history:
            fig = go.Figure(
                go.Scatter(
                    x=list(range(1, len(history) + 1)), y=history, mode="lines", line={"color": COLORS["reseau_keras"], "width": 2},
                    hovertemplate="Époque %{x}<br>Perte %{y:.4f}<extra></extra>",
                )
            )  # fmt: skip
            charts.layout(fig, 270)
            fig.update_xaxes(title="Époque")
            fig.update_yaxes(title="Perte d'apprentissage", rangemode="tozero")
            charts.show(fig, "keras-loss")
        else:
            st.caption("Aucun réseau Keras dans le dernier entraînement.")

# --- Démonstration --------------------------------------------------------------------------------
TITLES = {
    "reception": "Réception du fichier",
    "validation": "Contrôle de la ligne",
    "historique": "Recherche du passé du client",
    "variables": "Calcul des variables",
    "modele": "Avis du modèle",
    "anomalie": "Détection d'anomalie",
    "fusion": "Calcul du score de risque",
    "explication": "Décision et explication",
}


def summary(step: dict) -> str:
    r = step["resultat"]
    match step["etape"]:
        case "reception":
            return f"{r['octets']} octets lus, {r['colonnes']} colonnes reconnues."
        case "validation":
            if r["acceptee"]:
                return "Ligne acceptée : colonnes, types, montant et date sont corrects."
            return (
                "Ligne rejetée : " + ", ".join(t.label(t.REASONS, k).lower() for k in r["rejets"]) + ". Le pipeline s'arrête ici."
            )
        case "historique":
            who = "Client connu" if r["client_connu"] else "Client inconnu"
            if not r["operations"]:
                return f"{who}, aucune opération antérieure."
            return f"{who}, {r['operations']} opérations antérieures, {t.number(r['montant_moyen'], 2)} MAD en moyenne."
        case "variables":
            return f"{r['nombre']} variables calculées, puis codées en {r['colonnes_modele']} colonnes pour les modèles."
        case "modele":
            return f"Probabilité de fraude : {t.percent(r['probabilite'], 1)}."
        case "anomalie":
            return f"Rareté de l'opération : {t.percent(r['score'], 1)}. Aucun exemple de fraude n'est utilisé."
        case "fusion":
            return f"Score de {t.number(r['score_risque'], 1)} sur 100, niveau {t.LEVELS[r['niveau']].lower()}."
        case _:
            return "Une alerte serait créée pour l'analyste." if r["alerte"] else "Aucune alerte : le score reste sous le seuil."


def detail(step: dict, position: int) -> None:
    r = step["resultat"]
    if step["etape"] == "variables":
        frame = pd.DataFrame(
            [{"Variable": v["libelle"], "Nom technique": v["variable"], "Valeur": str(v["valeur"])} for v in r["valeurs"]]
        )
        st.dataframe(frame, hide_index=True, width="stretch", height=250)
    elif step["etape"] == "modele":
        name = t.label(NAMES, r["modele"])
        st.html(
            t.meter(
                name,
                r["probabilite"],
                COLORS.get(r["modele"], charts.BLUE),
                f"{r['algorithme']}, sortie brute {t.number(r['sortie_brute'], 4)} avant calibration",
            )
        )
    elif step["etape"] == "fusion":
        if len(r["poids"]) > 1:
            vote = " + ".join(f"{t.number(w, 1)} × {t.label(NAMES, k)}" for k, w in r["poids"].items())
            st.markdown(f"Vote : {vote}, puis calibration = **{t.percent(r['probabilite_fraude'], 1)}**")
        st.markdown(
            f"Score : 100 × ({t.number(r['alpha'], 2)} × {t.number(r['probabilite_fraude'], 4)} + "
            f"{t.number(r['beta'], 2)} × {t.number(r['score_anomalie'], 4)}) = **{t.number(r['score_risque'], 1)}**"
        )
        cuts = r["seuils"]
        st.caption(
            f"Seuils : moyen {t.number(cuts['moyen'], 1)}, élevé {t.number(cuts['eleve'], 1)}, critique {t.number(cuts['critique'], 1)}."
        )
    elif step["etape"] == "explication":
        charts.show(charts.contributions(r["facteurs"]), f"trace-factors-{position}")
        st.caption("Rouge : augmente la probabilité. Bleu : la diminue. L'analyste garde la décision finale.")


with live:
    if not client.can_operate():
        st.info("La démonstration est réservée aux analystes et aux administrateurs, car elle affiche des données de clients.")
    else:
        st.write("Une transaction traverse le vrai pipeline de l'API, avec le modèle actif. Rien n'est enregistré.")
        samples = client.fetch("/pipeline/examples")
        labels = {
            "critique": "Transaction importée, niveau critique", "eleve": "Transaction importée, niveau élevé",
            "moyen": "Transaction importée, niveau moyen", "faible": "Transaction importée, niveau faible",
            "invalide": "Ligne invalide, montant négatif",
        }  # fmt: skip
        by_label = {labels[s["niveau"]]: s for s in samples}
        if not by_label:
            st.info("Importez et analysez un lot pour rejouer une transaction, ou remplissez le formulaire.")
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        choice = c1.selectbox("Transaction de départ", [*by_label, "Saisie libre"])
        slow = c2.toggle(
            "Avancer pas à pas", value=True, help="Marque une pause entre les étapes. Les durées affichées restent les vraies."
        )
        sample = by_label.get(choice)
        base = sample["transaction"] if sample else {
            "id_transaction": "demo-directe", "ts": "2026-06-20T03:10:42", "id_client": "C000677", "id_commercant": "M00001",
            "categorie": "electronique", "montant": 4200.0, "canal": "en_ligne", "ville": "Casablanca", "pays": "FR", "type_carte": "credit",
        }  # fmt: skip

        def options(mapping: dict, current: str) -> list[str]:
            return list(mapping) if current in mapping else [*mapping, current]

        with st.form("trace"):
            k = choice
            f1, f2, f3, f4 = st.columns(4)
            record = dict(base)
            record["montant"] = f1.text_input("Montant (MAD)", str(base["montant"]), key=f"m-{k}", max_chars=20)
            record["ts"] = f2.text_input("Date et heure", base["ts"], key=f"d-{k}", max_chars=40)
            record["id_client"] = f3.text_input("Client", base["id_client"], key=f"c-{k}", max_chars=64)
            record["ville"] = f4.text_input("Ville", base["ville"], key=f"v-{k}", max_chars=64)
            f1, f2, f3, f4 = st.columns(4)
            for column, field, title, mapping in (
                (f1, "categorie", "Catégorie", t.CATEGORIES), (f2, "canal", "Canal", t.CHANNELS),
                (f3, "pays", "Pays", t.COUNTRIES), (f4, "type_carte", "Carte", t.CARDS),
            ):  # fmt: skip
                choices = options(mapping, base[field])
                record[field] = column.selectbox(
                    title,
                    choices,
                    index=choices.index(base[field]),
                    format_func=lambda v, m=mapping: t.label(m, v),
                    key=f"{field}-{k}",
                )
            start = st.form_submit_button("Exécuter le pipeline", type="primary", icon=":material/play_arrow:")

        if start:
            try:
                with st.spinner("Exécution du pipeline"):
                    result = client.call("POST", "/pipeline/trace", json=record)
            except client.ApiError as exc:
                st.error(exc.message)
                st.stop()
            for i, step in enumerate(result["etapes"], 1):
                rejected = step["etape"] == "validation" and not step["resultat"]["acceptee"]
                title = TITLES[step["etape"]]
                if step["etape"] == "modele":
                    title = f"{title} {t.label(NAMES, step['resultat']['modele'])}"
                with st.container(border=True, key=f"card-trace-{i}"):
                    left, right = st.columns([5, 1], vertical_alignment="center")
                    left.markdown(f"**{i}. {title}**  \n{summary(step)}")
                    right.html(f'<div style="text-align:right"><b class="num">{t.number(step["duree_ms"], 1)} ms</b></div>')
                    if rejected:
                        st.error("Cette ligne n'atteint jamais les modèles.")
                    detail(step, i)
                if slow:
                    time.sleep(0.7)
            if result["acceptee"]:
                level = result["niveau"]
                st.html(
                    f'<div class="case"><div>{t.pill("Niveau " + t.LEVELS[level].lower(), t.LEVEL_COLORS[level])}'
                    f"<h3>{'Alerte à examiner' if result['alerte'] else 'Aucune alerte'}</h3>"
                    f'<span class="muted">Durée totale : {t.number(result["duree_totale_ms"])} ms, version {escape(result["version_modele"])}</span></div>'
                    f'<div class="score"><b class="num">{t.number(result["score_risque"], 1)}</b><br><span>score de risque sur 100</span></div></div>'
                )
                same = sample and sample["score_enregistre"] is not None and str(base["montant"]) == record["montant"]
                unchanged = same and all(record[f] == base[f] for f in base if f != "montant")
                if unchanged and sample["version_enregistree"] == result["version_modele"]:
                    st.caption(f"Score enregistré lors de l'analyse du lot : {t.number(sample['score_enregistre'], 1)}.")
                elif unchanged:
                    st.caption(
                        f"Le lot avait été analysé avec la version {sample['version_enregistree']} : "
                        f"score de {t.number(sample['score_enregistre'], 1)}."
                    )

# --- Traçabilité ----------------------------------------------------------------------------------
with proof:
    stages = data["etapes"]
    if not stages:
        st.info("Le fichier dvc.lock n'est pas accessible par l'API. Lancez « dvc repro » pour le produire.")
    else:
        st.write(
            "Étapes verrouillées par DVC. L'empreinte change dès qu'un fichier change : elle prouve quelles données ont servi."
        )
        rows = [
            {
                "Étape": s["etape"], "Commande": s["commande"], "Entrées": len(s["entrees"]), "Fichier produit": o["chemin"],
                "Taille (Ko)": o["taille"] / 1024, "Empreinte MD5": o["empreinte"],
            }
            for s in stages for o in s["sorties"]
        ]  # fmt: skip
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch", height=560,
            column_config={"Taille (Ko)": st.column_config.NumberColumn(format="%.0f")},
        )  # fmt: skip
        st.caption(
            "Pour rejouer l'entraînement : « dvc repro ». Pour voir les versions du modèle : MLflow, http://localhost:5000."
        )
