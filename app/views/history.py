import pandas as pd
import streamlit as st
from ui import client
from ui import theme as t

t.header("Historique", "Fichiers importés, analyses exécutées et version du modèle utilisée.")
lots = client.fetch("/transactions/batches", limit=500)
if not lots:
    st.info("Aucun fichier importé pour le moment.")
    st.stop()
st.dataframe(
    pd.DataFrame(
        {
            "Lot": [b["id"] for b in lots],
            "Fichier": [b["fichier"] for b in lots],
            "Importé le": pd.to_datetime([b["importe_le"] for b in lots]),
            "Par": [b["importe_par"] for b in lots],
            "Transactions": [b["nb_transactions"] for b in lots],
            "Rejets": [b["rapport"]["lignes_rejetees"] for b in lots],
            "Alertes": [b["nb_alertes"] for b in lots],
            "État": ["Analysé" if b["analyse_id"] else "En attente" for b in lots],
            "Modèle": [b["version_modele"] or "" for b in lots],
        }
    ),
    hide_index=True, width="stretch", column_config={"Importé le": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm")},
)  # fmt: skip

done = [b for b in lots if b["analyse_id"]]
if done:
    names = {b["analyse_id"]: f"Lot {b['id']} : {b['fichier']}" for b in done}
    st.subheader("Détail d'une analyse", anchor=False)
    chosen = st.selectbox("Analyse", list(names), format_func=names.get, label_visibility="collapsed")
    run = client.fetch(f"/analysis/{chosen}", limit=200)
    conf = run["configuration"]
    a, b = st.columns([1, 2], gap="large")
    with a.container(border=True, key="card-4-1"):
        t.level_strip(run["niveaux"])
        s = conf["seuils"]
        st.caption(
            f"Seuils appliqués : moyen {t.number(s['moyen'], 1)}, élevé {t.number(s['eleve'], 1)}, critique {t.number(s['critique'], 1)}. "
            f"Pondération alpha : {t.number(conf['alpha'], 2)}."
        )
    b.dataframe(
        pd.DataFrame(
            {
                "Transaction": [r["id_transaction"] for r in run["resultats"]],
                "Score": [r["score_risque"] for r in run["resultats"]],
                "Niveau": [t.LEVELS[r["niveau"]] for r in run["resultats"]],
                "Probabilité": [100 * r["probabilite_fraude"] for r in run["resultats"]],
                "Anomalie": [100 * r["score_anomalie"] for r in run["resultats"]],
                "Décision": [t.STATUSES.get(r["statut"], "Aucune alerte") for r in run["resultats"]],
            }
        ),
        hide_index=True, width="stretch", height=320,
        column_config={
            "Score": st.column_config.NumberColumn(format="%.1f"),
            "Probabilité": st.column_config.NumberColumn(format="%.1f %%"),
            "Anomalie": st.column_config.NumberColumn(format="%.1f %%"),
        },
    )  # fmt: skip
    b.caption("Les 200 scores les plus élevés de l'analyse.")
