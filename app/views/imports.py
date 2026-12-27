import pandas as pd
import streamlit as st
from ui import client
from ui import theme as t

t.header("Import et analyse", "Déposez un fichier : il est contrôlé ligne par ligne, puis analysé par le modèle.")


def report(data: dict) -> None:
    t.tiles(
        [
            ("Lignes lues", t.number(data["lignes_lues"]), ""),
            ("Transactions retenues", t.number(data["lignes_valides"]), "prêtes pour l'analyse"),
            ("Lignes rejetées", t.number(data["lignes_rejetees"]), "non enregistrées"),
        ]
    )
    if data["rejets"]:
        a, b = st.columns([1, 1.6])
        reasons = {"Motif de rejet": [t.label(t.REASONS, k) for k in data["rejets"]], "Lignes": list(data["rejets"].values())}
        a.dataframe(reasons, hide_index=True, width="stretch")
        if data["exemples"]:
            sample = pd.DataFrame(data["exemples"])
            sample["motif"] = [t.label(t.REASONS, m) for m in sample["motif"]]
            sample.columns = ["Ligne", "Motif", "Transaction"]
            b.dataframe(sample, hide_index=True, width="stretch", height=220)
    for key, count in data["avertissements"].items():
        st.warning(f"{t.label(t.REASONS, key)} : {t.number(count)}. Ces transactions restent dans le lot.")


with st.container(border=True, key="card-5-1"):
    file = st.file_uploader("Fichier de transactions", type=["csv", "xlsx", "jsonl"], help="20 Mo et 100 000 lignes au maximum")
    with st.expander("Colonnes attendues"):
        st.markdown(
            "**Obligatoires** : `id_transaction`, `ts`, `id_client`, `id_commercant`, `categorie`, `montant`, `canal`, `pays`.  \n"
            "**Facultatives** : `ville`, `type_carte`.  \n"
            "Des fichiers prêts à importer se trouvent dans le dossier `data/samples` du projet."
        )
    if st.button("Importer et contrôler", type="primary", disabled=file is None):
        st.session_state.pop("last_run", None)
        st.session_state.pop("last_import", None)
        try:
            with st.spinner("Contrôle du fichier"):
                answer = client.call("POST", "/transactions/import", files={"file": (file.name, file.getvalue())})
            st.session_state["last_import"] = answer
        except client.ApiError as exc:
            st.error(exc.message)
            if isinstance(exc.details, dict) and "rejets" in exc.details:
                report(exc.details)

if lot := st.session_state.get("last_import"):
    with st.container(border=True, key="card-5-2"):
        st.subheader(f"Contrôle du lot {lot['lot_id']} : {lot['fichier']}", anchor=False)
        report(lot["rapport"])
        if "last_run" not in st.session_state and st.button("Lancer l'analyse", type="primary", icon=":material/play_arrow:"):
            try:
                with st.spinner(f"Analyse de {t.number(lot['nb_transactions'])} transactions"):
                    st.session_state["last_run"] = client.call("POST", "/analysis/run", json={"lot_id": lot["lot_id"]})
                st.rerun()
            except client.ApiError as exc:
                st.error(exc.message)

if run := st.session_state.get("last_run"):
    with st.container(border=True, key="card-5-3"):
        st.subheader("Résultat de l'analyse", anchor=False)
        a, b = st.columns([1, 1.5], gap="large")
        with a:
            st.markdown(f"**{t.number(run['nb_alertes'])} alertes** sur {t.number(run['nb_transactions'])} transactions")
            t.level_strip(run["niveaux"])
            moved = [d["libelle"] for d in run["derive"] if d["etat"] != "stable"]
            if not run["derive"]:
                st.caption("Dérive non mesurée : le lot compte moins de 200 transactions.")
            elif moved:
                st.warning("Ce lot diffère des données d'entraînement : " + ", ".join(moved[:4]) + ".")
            else:
                st.caption("Le lot ressemble aux données d'entraînement : aucune dérive notable.")
            st.page_link("views/alerts.py", label="Ouvrir la file d'alertes", icon=":material/arrow_forward:")
        rows = [r for r in run["resultats"] if r["alerte_id"]][:8]
        if rows:
            b.dataframe(
                pd.DataFrame(
                    {
                        "Alerte": [r["alerte_id"] for r in rows],
                        "Score": [r["score_risque"] for r in rows],
                        "Probabilité": [100 * r["probabilite_fraude"] for r in rows],
                        "Anomalie": [100 * r["score_anomalie"] for r in rows],
                        "Premier facteur": [r["facteurs"][0]["facteur"] for r in rows],
                    }
                ),
                hide_index=True, width="stretch",
                column_config={
                    "Score": st.column_config.NumberColumn(format="%.0f"),
                    "Probabilité": st.column_config.NumberColumn(format="%.0f %%"),
                    "Anomalie": st.column_config.NumberColumn(format="%.0f %%"),
                },
            )  # fmt: skip

waiting = [b for b in client.fetch("/transactions/batches", limit=500) if not b["analyse_id"]]
waiting = [b for b in waiting if b["id"] != (st.session_state.get("last_import") or {}).get("lot_id")]
if waiting:
    st.subheader("Lots en attente d'analyse", anchor=False)
    for b in waiting:
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown(
            f"Lot {b['id']} : {b['fichier']}, {t.number(b['nb_transactions'])} transactions, importé le {t.when(b['importe_le'])}"
        )
        if c2.button("Analyser", key=f"run-{b['id']}", width="stretch"):
            try:
                with st.spinner("Analyse en cours"):
                    result = client.call("POST", "/analysis/run", json={"lot_id": b["id"]})
                imported = {
                    "lot_id": b["id"],
                    "fichier": b["fichier"],
                    "rapport": b["rapport"],
                    "nb_transactions": b["nb_transactions"],
                }
                st.session_state.update(last_run=result, last_import=imported)
                st.rerun()
            except client.ApiError as exc:
                st.error(exc.message)
