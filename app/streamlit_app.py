"""Interface analyste pour l’API de détection de fraude."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st
from ui import api
from ui.styles import CSS

st.set_page_config(page_title="Veille fraude", page_icon="◈", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

NAV = {
    "Tableau de bord": "dashboard",
    "Alertes": "alerts",
    "Importer un lot": "import",
    "Modèle": "model",
    "Comptes et audit": "admin",
    "Assistant": "assistant",
}


def call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except api.ApiError as exc:
        st.error(str(exc))
        return None


def heading(title: str, description: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{description}</p></div>', unsafe_allow_html=True)


def login_panel():
    st.markdown("<div class='eyebrow'>ESPACE DE SURVEILLANCE</div>", unsafe_allow_html=True)
    st.title("Veille fraude")
    st.write("Analysez les opérations signalées et gardez une trace des décisions.")
    with st.form("login"):
        email = st.text_input("Adresse e-mail", placeholder="analyste@organisation.ma")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
    if submitted:
        result = call(api.post, "/api/v1/auth/login", "", json={"email": email, "mot_de_passe": password})
        if result:
            st.session_state.token = result["access_token"]
            st.session_state.user = result["utilisateur"]
            st.rerun()
    st.caption(f"API : {api.BASE_URL}")


def dashboard(token: str):
    heading("Vue d’ensemble", "Activité analysée, priorités et décisions humaines.")
    k = call(api.get, "/api/v1/dashboard/summary", token)
    if not k:
        return
    cols = st.columns(4)
    cols[0].metric("Transactions analysées", f"{k['transactions_analysees']:,}".replace(",", " "))
    cols[1].metric(
        "Alertes ouvertes et traitées", f"{k['alertes']:,}".replace(",", " "), f"{k['taux_signalement']:.1%} des opérations"
    )
    cols[2].metric("Montant analysé", f"{k['montant_total']:,.0f} MAD".replace(",", " "))
    cols[3].metric("Montant signalé", f"{k['montant_signale']:,.0f} MAD".replace(",", " "))
    if k["lots_en_attente"]:
        st.warning(f"{k['lots_en_attente']} lot(s) attendent une analyse.")
    left, right = st.columns([1.6, 1])
    with left:
        st.subheader("Activité quotidienne")
        if k["serie"]:
            frame = pd.DataFrame(k["serie"]).melt(
                id_vars="jour", value_vars=["transactions", "alertes"], var_name="type", value_name="nombre"
            )
            fig = px.line(
                frame,
                x="jour",
                y="nombre",
                color="type",
                markers=True,
                color_discrete_map={"transactions": "#167b72", "alertes": "#d39a32"},
            )
            fig.update_layout(
                height=330,
                margin=dict(l=8, r=8, t=12, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title_text="",
                xaxis_title="",
                yaxis_title="Opérations",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Aucune analyse enregistrée. Importez un lot pour commencer.")
    with right:
        st.subheader("Alertes par niveau")
        levels = pd.DataFrame([{"Niveau": name.title(), "Alertes": value} for name, value in k["par_niveau"].items()])
        if levels["Alertes"].sum():
            fig = px.bar(
                levels,
                x="Alertes",
                y="Niveau",
                orientation="h",
                color="Niveau",
                color_discrete_map={"Moyen": "#d9b75d", "Eleve": "#db8448", "Critique": "#b74d4d"},
            )
            fig.update_layout(
                height=330,
                showlegend=False,
                margin=dict(l=8, r=8, t=12, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Aucune alerte pour le moment.")
    st.subheader("Suivi des alertes")
    st.dataframe(
        pd.DataFrame([{"Statut": s.replace("_", " ").title(), "Nombre": n} for s, n in k["par_statut"].items()]),
        hide_index=True,
        use_container_width=True,
    )
    st.markdown(
        '<p class="footnote">Les scores servent à prioriser l’examen. Une alerte ne constitue pas une preuve de fraude.</p>',
        unsafe_allow_html=True,
    )


def alerts_page(token: str, user: dict):
    heading("Alertes", "Filtrez les opérations signalées, puis consignez votre décision.")
    c1, c2, c3, c4 = st.columns([1, 1.2, 1, 1.5])
    levels = c1.multiselect("Niveau", ["moyen", "eleve", "critique"], default=[])
    statuses = c2.multiselect("Statut", ["a_examiner", "confirmee", "ecartee", "resolue"], default=["a_examiner"])
    sort = c3.selectbox("Trier par", ["score", "date", "montant", "probabilite", "anomalie"])
    query = c4.text_input("Transaction ou client")
    p1, p2, p3 = st.columns(3)
    start = p1.date_input("Depuis", value=None)
    end = p2.date_input("Jusqu’au", value=None)
    limit = p3.selectbox("Lignes", [25, 50, 100], index=1)
    page = st.number_input("Page", min_value=1, value=1, step=1, horizontal=True)
    params = {
        "niveau": levels,
        "statut": statuses,
        "tri": sort,
        "ordre": "desc",
        "recherche": query or None,
        "limit": limit,
        "offset": (page - 1) * limit,
    }
    if start:
        params["date_debut"] = start.isoformat()
    if end:
        params["date_fin"] = end.isoformat()
    result = call(api.get, "/api/v1/alerts", token, **params)
    if result is None:
        return
    st.caption(f"{result['total']} alerte(s) correspondent à ces filtres.")
    rows = result["alertes"]
    if rows:
        frame = pd.DataFrame(rows)
        columns = [
            "id",
            "niveau",
            "score_risque",
            "statut",
            "ts",
            "montant",
            "categorie",
            "pays",
            "id_transaction",
            "id_client",
            "assigne_nom",
        ]
        frame = frame[columns].rename(
            columns={
                "id": "Alerte",
                "niveau": "Niveau",
                "score_risque": "Score / 100",
                "statut": "Statut",
                "ts": "Date",
                "montant": "Montant",
                "categorie": "Catégorie",
                "pays": "Pays",
                "id_transaction": "Transaction",
                "id_client": "Client",
                "assigne_nom": "Assignée à",
            }
        )
        st.dataframe(
            frame,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Score / 100": st.column_config.ProgressColumn("Score / 100", min_value=0, max_value=100, format="%.1f"),
                "Montant": st.column_config.NumberColumn(format="%.2f MAD"),
            },
        )
        if user["role"] != "superviseur":
            with st.expander("Ouvrir une alerte"):
                ids = {f"#{row['id']} · {row['id_transaction']} · {row['score_risque']:.1f}": row["id"] for row in rows}
                choice = st.selectbox("Alerte", list(ids))
                detail = call(api.get, f"/api/v1/alerts/{ids[choice]}", token)
                if detail:
                    st.write(f"**{detail['niveau'].title()} — score {detail['score_risque']:.1f}/100**")
                    st.write(
                        f"Probabilité fraude : {detail['probabilite_fraude']:.1%} · score anomalie : {detail['score_anomalie']:.3f}"  # noqa: E501
                    )
                    st.write("**Facteurs à examiner**")
                    if detail["facteurs"]:
                        st.dataframe(pd.DataFrame(detail["facteurs"]), hide_index=True, use_container_width=True)
                    else:
                        st.caption("Aucun facteur explicatif disponible.")
                    with st.form(f"alert-{detail['id']}"):
                        options = ["(inchangé)", *detail["transitions"]]
                        status = st.selectbox("Décision", options, format_func=lambda x: x.replace("_", " ").title())
                        assignable = call(api.get, "/api/v1/users/assignables", token) or []
                        assignees = {0: "Non assignée", **{item["id"]: item["nom"] for item in assignable}}
                        assignee_ids = list(assignees)
                        current_assignee = detail["assigne_a"] or 0
                        if current_assignee not in assignees:
                            assignees[current_assignee] = detail["assigne_nom"] or "Compte indisponible"
                            assignee_ids.append(current_assignee)
                        assignee = st.selectbox(
                            "Assignée à",
                            assignee_ids,
                            index=assignee_ids.index(current_assignee),
                            format_func=lambda value: assignees[value],
                        )
                        comment = st.text_area("Commentaire", value=detail["commentaire"], max_chars=2000)
                        if st.form_submit_button("Enregistrer la décision", type="primary"):
                            body = {"commentaire": comment}
                            if status != "(inchangé)":
                                body["statut"] = status
                            if assignee != current_assignee:
                                body["assigne_a"] = assignee or None
                            saved = call(api.patch, f"/api/v1/alerts/{detail['id']}", token, json=body)
                            if saved:
                                st.success("Décision enregistrée.")
                                st.rerun()
                    if detail["historique"]:
                        st.markdown("**Historique**")
                        st.dataframe(pd.DataFrame(detail["historique"]), hide_index=True, use_container_width=True)
    else:
        st.info("Aucune alerte avec ces filtres.")
    export_params = {key: value for key, value in params.items() if key not in ("tri", "ordre", "limit", "offset")}
    export = call(api.get, "/api/v1/alerts/export", token, **export_params)
    if export:
        st.download_button("Télécharger le CSV filtré", export, "alertes.csv", "text/csv")


def import_page(token: str, user: dict):
    heading("Importer un lot", "Validez un fichier de transactions avant de lancer son analyse.")
    if user["role"] == "superviseur":
        st.info("Le rôle superviseur permet la consultation. Un analyste ou administrateur peut importer un lot.")
        return
    file = st.file_uploader(
        "Fichier de transactions",
        type=["csv", "xlsx", "xls"],
        help="Le fichier doit contenir les colonnes transaction documentées dans le guide.",
    )
    if file and st.button("Importer et valider", type="primary"):
        result = call(
            api.post,
            "/api/v1/transactions/import",
            token,
            files={"file": (file.name, file.getvalue(), file.type or "application/octet-stream")},
        )
        if result:
            st.session_state.last_batch = result["lot_id"]
            st.success(f"Lot {result['lot_id']} importé : {result['nb_transactions']} transactions valides.")
            st.json(result["rapport"])
    batches = call(api.get, "/api/v1/transactions/batches", token, limit=50)
    if batches:
        st.subheader("Lots récents")
        frame = pd.DataFrame(batches).rename(
            columns={
                "id": "Lot",
                "fichier": "Fichier",
                "importe_le": "Importé le",
                "importe_par": "Importé par",
                "nb_transactions": "Transactions",
                "analyse_id": "Analyse",
                "nb_alertes": "Alertes",
                "version_modele": "Version du modèle",
            }
        )
        st.dataframe(
            frame[["Lot", "Fichier", "Importé le", "Importé par", "Transactions", "Analyse", "Alertes", "Version du modèle"]],
            hide_index=True,
            use_container_width=True,
        )
        pending = [b for b in batches if b["analyse_id"] is None]
        if pending:
            labels = {f"Lot {b['id']} · {b['fichier']} · {b['nb_transactions']} transactions": b["id"] for b in pending}
            selected = st.selectbox("Lot à analyser", list(labels), key="batch-analysis")
            if st.button("Analyser ce lot", type="primary"):
                result = call(api.post, "/api/v1/analysis/run", token, json={"lot_id": labels[selected]})
                if result:
                    st.success(f"Analyse terminée : {result['nb_alertes']} alertes sur {result['nb_transactions']} transactions.")
                    st.json({"analyse_id": result["id"], "niveaux": result["niveaux"], "derive": result["derive"]})


def model_page(token: str, user: dict):
    heading("Modèle", "Suivez la qualité du modèle et les versions actives.")
    st.link_button("Ouvrir MLflow · expériences, artefacts et registre", os.getenv("FRAUD_MLFLOW_URL", "http://localhost:5000"))
    data = call(api.get, "/api/v1/models/metrics", token)
    drift = call(api.get, "/api/v1/models/drift", token)
    if not data:
        return
    active = data["actif"]
    st.subheader(f"Version active · {active['version']}")
    st.write(
        f"Modèle : **{active['modele']}** · poids supervisé : **{active['alpha']:.2f}** · poids anomalie : **{active['beta']:.2f}**"  # noqa: E501
    )
    metrics = data["evaluation"]
    if metrics:
        cols = st.columns(5)
        for col, key, label in zip(
            cols,
            ("pr_auc", "precision", "rappel", "f1", "roc_auc"),
            ("PR-AUC", "Précision", "Rappel", "F1", "ROC-AUC"),
            strict=True,
        ):
            col.metric(label, f"{metrics.get(key, 0):.3f}")
        st.caption(
            f"Baseline PR-AUC : {metrics.get('baseline_pr_auc', 0):.3f} · Top 100 : {metrics.get('precision_top_100', 0):.1%}"
        )
    if user["role"] == "administrateur":
        with st.expander("Modifier la configuration pour les prochaines analyses"):
            with st.form("model-config"):
                version_options = [None, *[v["numero"] for v in data["versions"]]]
                labels = {
                    None: "Modèle local suivi par DVC",
                    **{v["numero"]: f"Version {v['numero']} · {v['version']}" for v in data["versions"]},
                }
                version = st.selectbox(
                    "Version",
                    version_options,
                    index=version_options.index(active["numero_registre"]),
                    format_func=lambda x: labels.get(x, str(x)),
                )
                alpha = st.slider("Poids de la classification", 0.0, 1.0, float(active["alpha"]), 0.05)
                a, b, c = st.columns(3)
                medium = a.number_input("Seuil moyen", 1.0, 99.0, float(active["seuils"]["moyen"]))
                high = b.number_input("Seuil élevé", 2.0, 99.0, float(active["seuils"]["eleve"]))
                critical = c.number_input("Seuil critique", 3.0, 100.0, float(active["seuils"]["critique"]))
                if st.form_submit_button("Enregistrer", type="primary"):
                    result = call(
                        api.patch,
                        "/api/v1/models/config",
                        token,
                        json={
                            "numero_registre": version,
                            "alpha": alpha,
                            "seuils": {"moyen": medium, "eleve": high, "critique": critical},
                        },
                    )
                    if result:
                        st.success("Configuration enregistrée pour les prochaines analyses.")
                        st.rerun()
    if data["versions"]:
        st.subheader("Registre des versions")
        st.dataframe(pd.DataFrame(data["versions"]), hide_index=True, use_container_width=True)
    if drift:
        st.subheader("Dérive des analyses récentes")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Analyse": x["analyse_id"], "Lot": x["lot_id"], "Date": x["execute_le"], "Variables": len(x["variables"])}
                    for x in drift
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )


def admin_page(token: str, user: dict):
    heading("Comptes et audit", "Gestion des accès et historique des actions.")
    if user["role"] != "administrateur":
        st.info("Cette page est réservée à l’administrateur.")
        return
    users = call(api.get, "/api/v1/users", token)
    if users is not None:
        st.subheader("Comptes")
        st.dataframe(pd.DataFrame(users), hide_index=True, use_container_width=True)
        with st.expander("Modifier un compte"):
            user_options = {f"{item['nom']} · {item['email']} · {item['role']}": item for item in users}
            chosen = st.selectbox("Compte", list(user_options), key="edit-user-select")
            current = user_options[chosen]
            with st.form("edit-user"):
                name = st.text_input("Nom", value=current["nom"])
                role = st.selectbox(
                    "Rôle",
                    ["analyste", "superviseur", "administrateur"],
                    index=["analyste", "superviseur", "administrateur"].index(current["role"]),
                )
                active = st.checkbox("Compte actif", value=current["actif"])
                password = st.text_input("Nouveau mot de passe (laisser vide pour conserver)", type="password")
                if st.form_submit_button("Enregistrer les changements", type="primary"):
                    body = {"nom": name, "role": role, "actif": active}
                    if password:
                        body["mot_de_passe"] = password
                    result = call(api.patch, f"/api/v1/users/{current['id']}", token, json=body)
                    if result:
                        st.success("Compte modifié.")
                        st.rerun()
        with st.expander("Créer un compte"):
            with st.form("create-user"):
                name = st.text_input("Nom")
                email = st.text_input("Adresse e-mail")
                password = st.text_input("Mot de passe (10 caractères minimum)", type="password")
                role = st.selectbox("Rôle", ["analyste", "superviseur", "administrateur"])
                if st.form_submit_button("Créer le compte", type="primary"):
                    result = call(
                        api.post,
                        "/api/v1/users",
                        token,
                        json={"nom": name, "email": email, "mot_de_passe": password, "role": role},
                    )
                    if result:
                        st.success("Compte créé.")
                        st.rerun()
    audit = call(api.get, "/api/v1/audit", token, limit=100)
    if audit is not None:
        st.subheader("Journal d’audit récent")
        st.dataframe(pd.DataFrame(audit), hide_index=True, use_container_width=True)


def assistant_page(token: str, user: dict):
    heading("Assistant d’examen", "Réponses fondées sur les procédures internes, avec leurs sources.")
    if user["role"] == "superviseur":
        st.info("Le rôle superviseur ne peut pas interroger l’assistant.")
        return
    with st.form("assistant"):
        question = st.text_area(
            "Votre question", placeholder="Quels contrôles effectuer pour une transaction inhabituelle ?", max_chars=500
        )
        alert_id = st.number_input("ID d’alerte (facultatif)", min_value=0, step=1, value=0)
        submitted = st.form_submit_button("Chercher dans les procédures", type="primary")
    if submitted:
        result = call(api.post, "/api/v1/assistant/query", token, json={"question": question, "alerte_id": int(alert_id) or None})
        if result:
            st.markdown(result["reponse"])
            if result["sources"]:
                st.markdown("**Sources**")
                for source in result["sources"]:
                    st.caption(f"{source['section']} · {source.get('fichier', '')}")
            st.caption(f"Mode : {result['mode']}. Vérifiez les éléments dans leur contexte avant toute décision.")


def main():
    if not st.session_state.get("token"):
        login_panel()
        return
    token, user = st.session_state.token, st.session_state.user
    with st.sidebar:
        st.markdown("# ◈ Veille fraude")
        st.caption(f"{user['nom']} · {user['role'].title()}")
        choices = [name for name in NAV if name != "Comptes et audit" or user["role"] == "administrateur"]
        choices = [name for name in choices if name != "Modèle" or user["role"] != "superviseur"]
        choices = [name for name in choices if name != "Assistant" or user["role"] != "superviseur"]
        page = st.radio("Navigation", choices, label_visibility="collapsed")
        st.divider()
        if st.button("Se déconnecter", use_container_width=True):
            st.session_state.clear()
            st.rerun()
        st.caption("Les décisions restent humaines. Les scores guident l’examen.")
    route = NAV[page]
    if route == "dashboard":
        dashboard(token)
    elif route == "alerts":
        alerts_page(token, user)
    elif route == "import":
        import_page(token, user)
    elif route == "model":
        model_page(token, user)
    elif route == "admin":
        admin_page(token, user)
    elif route == "assistant":
        assistant_page(token, user)


main()
