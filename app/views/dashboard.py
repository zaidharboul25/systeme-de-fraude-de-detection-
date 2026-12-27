import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui import charts, client
from ui import theme as t

t.header("Tableau de bord", "Activité analysée, alertes à traiter et répartition du risque.")

lots = [b for b in client.fetch("/transactions/batches", limit=500) if b["analyse_id"]]
if not lots:
    st.info("Aucune analyse pour le moment. Importez un fichier de transactions pour alimenter le tableau de bord.")
    if client.can_operate():
        st.page_link("views/imports.py", label="Importer des transactions", icon=":material/upload_file:")
    st.stop()

everything = client.fetch("/dashboard/summary")
first, last = (pd.Timestamp(d).date() for d in everything["periode"])
c1, c2, _ = st.columns([1.2, 1.2, 1.6])
names = {None: "Tous les lots"} | {b["id"]: f"Lot {b['id']} : {b['fichier']}" for b in lots}
lot = c1.selectbox("Lot", list(names), format_func=names.get)
period = c2.date_input("Période des transactions", (first, last), min_value=first, max_value=last, format="DD/MM/YYYY")
if len(period) != 2:
    st.info("Choisissez une date de fin pour actualiser les indicateurs.")
    st.stop()
data = client.fetch("/dashboard/summary", lot_id=lot, date_debut=str(period[0]), date_fin=str(period[1]))
if not data["transactions_analysees"]:
    st.info("Aucune transaction analysée sur cette période. Élargissez les dates ou changez de lot.")
    st.stop()

pending = data["par_statut"]["a_examiner"]
rate = data["taux_confirmation"]
t.tiles(
    [
        ("Alertes à examiner", t.number(pending), f"sur {t.number(data['alertes'])} alertes créées"),
        ("Transactions analysées", t.number(data["transactions_analysees"]), f"{t.compact(data['montant_total'])} MAD au total"),
        ("Part signalée", t.percent(data["taux_signalement"], 1), "des transactions analysées"),
        ("Montant signalé", t.compact(data["montant_signale"]), "MAD, transactions en alerte"),
        ("Alertes confirmées", "–" if rate is None else t.percent(rate), "des alertes tranchées"),
    ]
)

left, right = st.columns([2.1, 1])
with left.container(border=True, key="card-3-1", height="stretch"):
    st.subheader("Alertes dans le temps", anchor=False)
    serie = pd.DataFrame(data["serie"])
    serie["jour"] = pd.to_datetime(serie["jour"])
    if (serie["jour"].max() - serie["jour"].min()).days > 62:  # barres trop fines au jour : total par semaine
        serie = serie.set_index("jour").resample("W-MON", label="left", closed="left").sum().reset_index()
        st.caption("Total par semaine, car la période dépasse deux mois.")
    fig = go.Figure()
    others = serie["alertes"] - serie["critiques"]
    for name, values, color in (
        ("Critiques", serie["critiques"], t.LEVEL_COLORS["critique"]),
        ("Autres niveaux", others, "#b8c4d6"),
    ):
        fig.add_bar(
            x=serie["jour"], y=values, name=name, marker={"color": color, "line": {"color": "#fff", "width": 1.5}},
            customdata=serie["transactions"],
            hovertemplate="%{y} " + name.lower() + "<extra></extra>",
        )  # fmt: skip
    charts.layout(fig, 325, barmode="stack", bargap=0.35, hovermode="x unified")
    fig.update_layout(hoverlabel={"bgcolor": "#fff", "font": {"color": charts.INK}, "bordercolor": "#dbe1ea"})
    fig.update_xaxes(type="date", tickformat="%d/%m", showgrid=False, hoverformat="%d/%m/%Y")
    charts.show(fig, "serie")
with right.container(border=True, key="card-3-2", height="stretch"):
    st.subheader("Niveau des alertes", anchor=False)
    t.level_strip(data["par_niveau"])
    st.divider()
    st.subheader("Avancement", anchor=False)
    done = data["alertes"] - pending
    t.progress(
        done / data["alertes"] if data["alertes"] else 0.0,
        f"{t.number(done)} alertes traitées sur {t.number(data['alertes'])}",
    )
    s = data["par_statut"]
    st.caption(f"{s['confirmee']} confirmées, {s['ecartee']} écartées, {s['resolue']} résolues")

left, right = st.columns(2)
with left.container(border=True, key="card-3-3", height="stretch"):
    axes = {"Catégorie": ("par_categorie", t.CATEGORIES), "Canal": ("par_canal", t.CHANNELS), "Pays": ("par_pays", t.COUNTRIES)}
    st.subheader("Part de transactions signalées", anchor=False)
    axis = st.segmented_control("Répartir par", list(axes), default="Catégorie", label_visibility="collapsed") or "Catégorie"
    key, mapping = axes[axis]
    rows = sorted(data[key], key=lambda r: -r["taux"])
    names = [t.label(mapping, r["valeur"]) for r in rows]
    hover = [
        f"{n}<br>{t.number(r['alertes'])} alertes sur {t.number(r['transactions'])} transactions<br>{t.number(r['montant_signale'])} MAD signalés"
        for n, r in zip(names, rows, strict=True)
    ]
    charts.show(charts.hbar(names, [r["taux"] for r in rows], [t.percent(r["taux"], 1) for r in rows], hover), "repartition")
with right.container(border=True, key="card-3-4", height="stretch"):
    st.subheader("Distribution du score de risque", anchor=False)
    st.caption("Nombre de transactions par tranche de score. Échelle logarithmique : la plupart des scores sont inférieurs à 10.")
    dist = data["distribution_scores"]
    fig = go.Figure(
        go.Bar(
            x=[d["tranche"].replace(" à ", "\u2013") for d in dist], y=[d["n"] or None for d in dist], marker_color=charts.BLUE, width=0.7,
            text=[t.number(d["n"]) for d in dist], textposition="outside", textfont_color=charts.INK, cliponaxis=False,
            hovertemplate="Score de %{x}<br>%{text} transactions<extra></extra>",
        )
    )  # fmt: skip
    charts.layout(fig, 320)
    fig.update_yaxes(type="log", visible=False)
    fig.update_xaxes(showgrid=False, tickangle=0, tickfont_size=11, type="category")
    charts.show(fig, "distribution")

with st.expander("Voir les données en tableau"):
    table = serie.rename(
        columns={"jour": "Jour", "transactions": "Transactions", "alertes": "Alertes", "critiques": "Dont critiques"}
    )
    st.dataframe(table, hide_index=True, width="stretch")
