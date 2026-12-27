import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui import charts, client
from ui import theme as t

t.header("Modèle", "Performances mesurées sur une période jamais vue à l'entraînement, versions et dérive.")
with st.spinner("Lecture des métriques"):
    data = client.fetch("/models/metrics")
ev, active = data["evaluation"], data["actif"]
if not ev or not data["entrainement"]:
    st.info("Rapport indisponible : lancez « dvc repro », ou attendez la fin de l'entraînement en cours.")
    st.stop()
if active["version"] != ev["version"]:
    st.warning(f"La version active est {active['version']}. Les graphiques ci-dessous décrivent la version {ev['version']}.")

flagged = ev["par_seuil"]["moyen"]
low, high = ev["score_risque"]["pr_auc_ic95"]
t.tiles(
    [
        (
            "PR-AUC",
            t.number(ev["score_risque"]["pr_auc"], 2),
            f"entre {t.number(low, 2)} et {t.number(high, 2)} (confiance 95 %)",
        ),
        ("Baseline par règles", t.number(ev["baseline_regles"]["pr_auc"], 2), "PR-AUC sur la même période"),
        ("Fraudes détectées", t.percent(flagged["rappel"]), f"{flagged['vp']} sur {ev['fraudes_test']} donnent une alerte"),
        (
            "Précision critique",
            t.percent(ev["par_seuil"]["critique"]["precision"]),
            "des alertes critiques sont des fraudes",
        ),
        ("ROC-AUC", t.number(ev["score_risque"]["roc_auc"], 2), "en complément"),
    ]
)
st.caption(
    f"Test : {t.number(ev['transactions_test'])} transactions du {t.when(ev['periode_test'][0], False)} au "
    f"{t.when(ev['periode_test'][1], False)}. Données synthétiques : ces résultats ne valent pas pour des données bancaires réelles."
)

perf, progress, compare, versions, drift = st.tabs(["Performance", "Nouvelles données", "Choix du modèle", "Versions", "Dérive"])
with progress:
    cmp = data.get("comparaison")
    if not cmp:
        st.info("Aucune comparaison disponible. Lancez « dvc repro » pour la produire.")
    else:
        old, new = cmp["versions"]["reference"], cmp["versions"]["nouveau"]
        st.write(f"Modèle de référence **{old}** face au modèle entraîné avec les données générées **{new}**, seuil moyen.")
        rows = []
        for key, name in (("test", "Juin, données d'origine"), ("test_genere", "Juin, nouveaux clients générés")):
            for model, title in (("reference", "Référence"), ("nouveau", "Nouveau")):
                m, at = cmp[key][model], cmp[key][model]["par_seuil"]["moyen"]
                rows.append(
                    {
                        "Test": name,
                        "Modèle": title,
                        "PR-AUC": m["pr_auc"],
                        "Fraudes détectées": f"{at['vp']} sur {cmp[key]['fraudes']}",
                        "Fausses alertes": at["fp"],
                        "Précision": 100 * at["precision"],
                    }
                )
        percent = st.column_config.NumberColumn(format="%.0f %%")
        config = {"PR-AUC": st.column_config.NumberColumn(format="%.3f"), "Précision": percent}
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config=config)
        st.caption(
            "Attention (E1) : les seuils moyens diffèrent entre les deux modèles (rappel différent). "
            "Sur juin, la PR-AUC est équivalente ; la baisse des fausses alertes reflète surtout le choix du point de fonctionnement. "
            "Juin ayant déjà servi à comparer plusieurs versions, il ne constitue plus un test indépendant."
        )
        trips = cmp["test_genere"]["part_signalee_par_scenario"].get("voyage_legitime")
        if trips:
            st.write(
                f"Voyages légitimes signalés à tort : **{t.percent(trips['reference'])}** avec la référence, "
                f"**{t.percent(trips['nouveau'])}** avec le nouveau modèle ({trips['n']} opérations)."
            )
        st.caption(
            "Le second test vient du même générateur que les données ajoutées : il avantage le nouveau modèle et reste synthétique."
        )
with perf:
    a, b = st.columns(2)
    with a.container(border=True, key="card-6-1", height="stretch"):
        st.subheader("Précision et rappel", anchor=False)
        curve = ev["courbe_pr"]
        fig = go.Figure(
            go.Scatter(
                x=curve["rappel"], y=curve["precision"], mode="lines", line={"color": charts.BLUE, "width": 2}, showlegend=False,
                hovertemplate="Rappel %{x:.0%}<br>Précision %{y:.0%}<extra></extra>",
            )
        )  # fmt: skip
        for lvl in ("moyen", "eleve", "critique"):
            m = ev["par_seuil"][lvl]
            fig.add_scatter(
                x=[m["rappel"]], y=[m["precision"]], mode="markers", name=f"Seuil {t.LEVELS[lvl].lower()}",
                marker={"size": 12, "color": t.LEVEL_COLORS[lvl], "line": {"color": "#fff", "width": 2}},
                hovertemplate=f"Seuil {t.LEVELS[lvl].lower()}<br>Rappel %{{x:.0%}}<br>Précision %{{y:.0%}}<extra></extra>",
            )  # fmt: skip
        charts.layout(fig, 340)
        fig.update_xaxes(title="Rappel : part des fraudes détectées", tickformat=".0%", range=[0, 1.02])
        fig.update_yaxes(title="Précision : part de vraies fraudes", tickformat=".0%", range=[0, 1.05])
        charts.show(fig, "pr")
    with b.container(border=True, key="card-6-2", height="stretch"):
        st.subheader("Ce que donne chaque seuil", anchor=False)
        lv = ev["par_seuil"]
        order = ["moyen", "eleve", "critique"]
        st.dataframe(
            pd.DataFrame(
                {
                    "À partir du niveau": [t.LEVELS[k] for k in order],
                    "Alertes": [lv[k]["vp"] + lv[k]["fp"] for k in order],
                    "Précision": [100 * lv[k]["precision"] for k in order],
                    "Rappel": [100 * lv[k]["rappel"] for k in order],
                    "F1": [lv[k]["f1"] for k in order],
                }
            ),
            hide_index=True, width="stretch",
            column_config={
                "Précision": st.column_config.NumberColumn(format="%.0f %%"),
                "Rappel": st.column_config.NumberColumn(format="%.0f %%"),
                "F1": st.column_config.NumberColumn(format="%.2f"),
            },
        )  # fmt: skip
        st.markdown("**Matrice de confusion, toutes alertes comprises**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Réalité": ["Fraude", "Légitime"],
                    "Signalée": [flagged["vp"], flagged["fp"]],
                    "Non signalée": [flagged["fn"], flagged["vn"]],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{flagged['fn']} fraudes restent non signalées et {flagged['fp']} transactions légitimes sont signalées à tort : "
            "c'est le prix d'un rappel élevé au niveau moyen."
        )
    a, b = st.columns(2)
    with a.container(border=True, key="card-6-3", height="stretch"):
        st.subheader("Variables les plus influentes", anchor=False)
        top = ev["importance"][:9]
        text = [t.number(i["importance"], 2) for i in top]
        hover = [f"{i['facteur']}<br>Contribution moyenne : {v}" for i, v in zip(top, text, strict=True)]
        charts.show(charts.hbar([i["facteur"] for i in top], [i["importance"] for i in top], text, hover), "importance")
        st.caption("Contribution SHAP moyenne, en valeur absolue.")
    with b.container(border=True, key="card-6-4", height="stretch"):
        st.subheader("Calibration", anchor=False)
        st.caption("Une probabilité est fiable si le taux de fraude observé lui ressemble.")
        cal = ev["calibration"]
        st.dataframe(
            pd.DataFrame(
                {
                    "Probabilité prédite": [c["tranche"] for c in cal],
                    "Transactions": [c["n"] for c in cal],
                    "Moyenne prédite": [100 * c["proba_moyenne"] for c in cal],
                    "Fraude observée": [100 * c["taux_observe"] for c in cal],
                }
            ),
            hide_index=True, width="stretch",
            column_config={
                "Moyenne prédite": st.column_config.NumberColumn(format="%.1f %%"),
                "Fraude observée": st.column_config.NumberColumn(format="%.1f %%"),
            },
        )  # fmt: skip
with compare:
    tr = data["entrainement"]
    names = sorted(tr["candidats"], key=lambda k: -tr["candidats"][k]["cv_pr_auc_mean"])
    a, b = st.columns([1.3, 1], gap="large")
    with a.container(border=True, key="card-6-5"):
        st.subheader("PR-AUC en validation croisée temporelle", anchor=False)
        vals = [tr["candidats"][k]["cv_pr_auc_mean"] for k in names]
        texts = [t.number(v, 2) for v in vals]
        hover = [
            f"{t.label(t.MODELS, k)}<br>PR-AUC {v}, écart-type {t.number(tr['candidats'][k]['cv_pr_auc_std'], 2)}"
            for k, v in zip(names, texts, strict=True)
        ]
        charts.show(charts.hbar([t.label(t.MODELS, k) for k in names], vals, texts, hover), "candidats")
    with b:
        weights = tr.get("poids_modeles", {})
        parts = ", ".join(f"{t.label(t.MODELS, k)} {t.percent(w)}" for k, w in weights.items())
        st.markdown(
            f"**Modèle retenu : {t.label(t.MODELS, tr['modele_retenu'])}.** "
            + (f"Part de chaque modèle dans la décision : {parts}." if len(weights) > 1 else "")
            + "\n\n"
            f"**Fusion.** Le score pondère la probabilité à {t.percent(tr['alpha'])} et l'anomalie à {t.percent(1 - tr['alpha'])}. "
            "Ces poids sont choisis sur le mois de validation.\n\n"
            f"**Anomalie seule.** PR-AUC de {t.number(ev['anomalie_seule']['pr_auc'], 2)} : utile en complément, insuffisante seule."
        )
with versions:
    if data["versions"]:
        st.dataframe(
            pd.DataFrame(
                {
                    "N°": [v["numero"] for v in data["versions"]],
                    "Version": [v["version"] for v in data["versions"]],
                    "Alias": [", ".join(v["alias"]) for v in data["versions"]],
                    "Créée le": pd.to_datetime([v["cree_le"] for v in data["versions"]]),
                    "PR-AUC": [v["metriques"].get("pr_auc") for v in data["versions"]],
                    "Rappel": [v["metriques"].get("rappel") for v in data["versions"]],
                    "Précision": [v["metriques"].get("precision") for v in data["versions"]],
                }
            ),
            hide_index=True, width="stretch", column_config={"Créée le": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm")},
        )  # fmt: skip
        st.caption("Registre MLflow. L'administrateur choisit la version active dans Administration.")
    else:
        st.info("Le registre MLflow n'est pas accessible. Le modèle local suivi par DVC reste utilisé.")
with drift:
    runs = [r for r in client.fetch("/models/drift") if r["variables"]]
    if not runs:
        st.info("La dérive est mesurée à partir de 200 transactions par lot. Aucun lot n'atteint ce volume.")
    else:
        names = {r["analyse_id"]: f"Lot {r['lot_id']}, analysé le {t.when(r['execute_le'])}" for r in runs}
        chosen = st.selectbox("Lot analysé", list(names), format_func=names.get)
        rows = next(r for r in runs if r["analyse_id"] == chosen)["variables"]
        states = {"stable": "Stable", "a_surveiller": "À surveiller", "derive": "Dérive"}
        st.dataframe(
            pd.DataFrame(
                {
                    "Variable": [r["libelle"] + (f" ({r['variable'][6:]})" if r["variable"].startswith("heure_") else "") for r in rows],
                    "PSI": [r["psi"] for r in rows],
                    "État": [states[r["etat"]] for r in rows],
                }
            ),
            hide_index=True, width="stretch", column_config={"PSI": st.column_config.NumberColumn(format="%.3f")},
        )  # fmt: skip
        st.caption("Indice de stabilité de population : stable sous 0,10, à surveiller jusqu'à 0,25, dérive au-delà.")
