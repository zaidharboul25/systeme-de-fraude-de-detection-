from html import escape

import pandas as pd
import streamlit as st
from ui import charts, client
from ui import theme as t

PAGE = 50
SORTS = {"Score": "score", "Montant": "montant", "Date": "date", "Anomalie": "anomalie"}
t.header("Alertes", "Choisissez une alerte dans la file pour voir ses facteurs et enregistrer une décision.")
if message := st.session_state.pop("alert_notice", None):
    st.toast(message, icon=":material/check_circle:")

c1, c2, c3, c4 = st.columns([1.6, 1.6, 1.4, 1], vertical_alignment="bottom")
status = c1.multiselect("Statut", list(t.STATUSES), ["a_examiner"], format_func=t.STATUSES.get, placeholder="Tous")
level = c2.multiselect("Niveau", ["critique", "eleve", "moyen"], format_func=t.LEVELS.get, placeholder="Tous")
search = c3.text_input("Transaction ou client", placeholder="Identifiant", max_chars=64)
with c4.popover("Filtres", icon=":material/tune:", width="stretch"):
    category = st.multiselect("Catégorie", list(t.CATEGORIES), format_func=t.CATEGORIES.get, placeholder="Toutes")
    channel = st.multiselect("Canal", list(t.CHANNELS), format_func=t.CHANNELS.get, placeholder="Tous")
    country = st.multiselect("Pays", list(t.COUNTRIES), format_func=t.COUNTRIES.get, placeholder="Tous")
    a, b = st.columns(2)
    low = a.number_input("Montant minimum", min_value=0.0, value=None, step=100.0)
    high = b.number_input("Montant maximum", min_value=0.0, value=None, step=100.0)
    start = a.date_input("Du", value=None, format="DD/MM/YYYY")
    end = b.date_input("Au", value=None, format="DD/MM/YYYY")
    mine = st.toggle("Seulement mes alertes") if client.can_operate() else False
    sort = st.selectbox("Trier par", list(SORTS))
    ascending = st.toggle("Ordre croissant")

filters = {
    "statut": status, "niveau": level, "recherche": search, "categorie": category, "canal": channel, "pays": country,
    "montant_min": low, "montant_max": high, "date_debut": str(start) if start else None, "date_fin": str(end) if end else None,
    "assigne_a": client.user()["id"] if mine else None,
}  # fmt: skip
signature = str((filters, sort, ascending))
if st.session_state.get("alert_signature") != signature:
    st.session_state.update(alert_signature=signature, alert_page=1)

page = st.session_state.get("alert_page", 1)
result = client.fetch(
    "/alerts", **filters, tri=SORTS[sort], ordre="asc" if ascending else "desc", limit=PAGE, offset=(page - 1) * PAGE
)
if not result["alertes"] and result["total"]:  # la dernière page s'est vidée après une décision
    st.session_state["alert_page"] = 1
    st.rerun()

queue, detail = st.columns([1, 1.12], gap="medium")
with queue:
    top, export = st.columns([2, 1], vertical_alignment="center")
    top.markdown(f"**{t.number(result['total'])} alertes**")
    if not result["total"]:
        st.info("Aucune alerte ne correspond à ces filtres.")
        st.stop()

    def download() -> bytes:
        return client.call("GET", "/alerts/export", raw=True, params=filters)

    export.download_button(
        "Exporter", download, "alertes.csv", "text/csv", icon=":material/download:", width="stretch", on_click="ignore",
        help="Fichier CSV des alertes filtrées",
    )  # fmt: skip
    rows = result["alertes"]
    table = pd.DataFrame(
        {
            "Score": [r["score_risque"] for r in rows],
            "Niveau": [t.LEVELS[r["niveau"]] for r in rows],
            "Montant": [r["montant"] for r in rows],
            "Catégorie": [t.label(t.CATEGORIES, r["categorie"]) for r in rows],
            "Date": pd.to_datetime([r["ts"] for r in rows]),
            "Statut": [t.STATUSES[r["statut"]] for r in rows],
        }
    )
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=640, on_select="rerun", selection_mode="single-row",
        key=f"queue-{hash(signature)}-{page}-{st.session_state.get('alert_round', 0)}",
        column_config={
            "Score": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100, width=95, color="#2370cd"),
            "Niveau": st.column_config.TextColumn(width=65),
            "Montant": st.column_config.NumberColumn(format="%.2f", width=80),
            "Date": st.column_config.DatetimeColumn(format="DD/MM HH:mm", width=90),
        },
    )  # fmt: skip
    pages = -(-result["total"] // PAGE)
    if pages > 1:
        p1, p2, p3 = st.columns([1, 1.4, 1], vertical_alignment="center")
        if p1.button("Précédent", disabled=page == 1, width="stretch"):
            st.session_state["alert_page"] = page - 1
            st.rerun()
        p2.html(f'<div style="text-align:center" class="muted">Page {page} sur {pages}</div>')
        if p3.button("Suivant", disabled=page == pages, width="stretch"):
            st.session_state["alert_page"] = page + 1
            st.rerun()

selected = event.selection.rows
alert = client.fetch(f"/alerts/{rows[selected[0] if selected and selected[0] < len(rows) else 0]['id']}")


def save(body: dict, message: str) -> None:
    try:
        client.call("PATCH", f"/alerts/{alert['id']}", json=body)
    except client.ApiError as exc:
        st.error(exc.message)
        return
    st.session_state["alert_notice"] = message
    if "statut" in body:
        st.session_state["alert_round"] = st.session_state.get("alert_round", 0) + 1
    st.rerun()


with detail.container(border=True, key="card-1-1"):
    st.html(
        f'<div class="case"><div>{t.pill("Niveau " + t.LEVELS[alert["niveau"]].lower(), t.LEVEL_COLORS[alert["niveau"]])} '
        f'<span class="pill">{t.STATUSES[alert["statut"]]}</span>'
        f'<h3 class="num">{t.number(alert["montant"], 2)} MAD</h3>'
        f'<span class="muted">Alerte {alert["id"]}, {escape(t.label(t.CATEGORIES, alert["categorie"]).lower())}, '
        f"le {t.when(alert['ts'])}</span></div>"
        f'<div class="score"><b class="num">{t.number(alert["score_risque"])}</b><br><span>score de risque sur 100</span></div></div>'
    )
    analyse, client_tab, log = st.tabs(["Analyse", "Transaction et client", f"Historique ({len(alert['historique'])})"])
    with analyse:
        a, b = st.columns(2, gap="medium")
        a.html(
            t.meter("Probabilité de fraude", alert["probabilite_fraude"], charts.BLUE, "Classification, d'après des cas connus")
        )
        b.html(
            t.meter("Score d'anomalie", alert["score_anomalie"], charts.ORANGE, "Rareté de l'opération, sans notion de fraude")
        )
        decision = alert.get("explication_decision") or {}
        if decision.get("contribution_fraude") is not None:
            st.markdown("**Décomposition du score final**")
            d1, d2, d3 = st.columns(3)
            d1.metric(
                "Contribution fraude", f"{decision['contribution_fraude']:.1f} pts", f"poids {t.percent(decision['alpha'])}"
            )
            d2.metric(
                "Contribution anomalie",
                f"{decision['contribution_anomalie']:.1f} pts",
                f"{t.percent(decision['part_anomalie'])} du score final",
            )
            seuil = decision.get("seuil_moyen")
            d3.metric("Seuil moyen appliqué", f"{seuil:.1f}" if seuil is not None else "—")
            if decision.get("declenchee_par_anomalie"):
                st.warning(decision["resume"])
            else:
                st.info(decision["resume"])
            details = []
            if decision.get("score_anomalie_brut_estime") is not None:
                details.append(f"Score brut Isolation Forest estimé : {decision['score_anomalie_brut_estime']:.4f}")
            if decision.get("bornes_anomalie"):
                low, high = decision["bornes_anomalie"]
                details.append(f"Bornes de normalisation : [{low:.4f}, {high:.4f}]")
            if decision.get("alerte_sans_anomalie") is not None:
                sans = "Oui" if decision["alerte_sans_anomalie"] else "Non"
                details.append(f"Alerte maintenue sans anomalie : {sans}")
            if details:
                st.caption(" · ".join(details) + " · Explication par règle de calcul sur les scores enregistrés.")
        if len(alert["modeles"]) > 1:
            st.markdown("**Avis de chaque modèle**")
            st.html(
                "".join(
                    t.meter(
                        t.label(t.MODELS, name), p, charts.BLUE,
                        f"compte pour {t.percent(alert['poids_modeles'].get(name, 0))} de la décision",
                    )
                    for name, p in alert["modeles"].items()
                )
            )  # fmt: skip
        st.markdown("**Facteurs contributifs**")
        charts.show(charts.contributions(alert["facteurs"]), f"factors-{alert['id']}")
        st.caption(
            "Rouge : augmente la probabilité estimée. Bleu : la diminue. Ces valeurs SHAP expliquent le calcul du modèle, "
            "pas la cause réelle de l'opération."
        )
    with client_tab:
        facts = [
            ("Client", alert["id_client"]), ("Commerçant", alert["id_commercant"]), ("Canal", t.label(t.CHANNELS, alert["canal"])),
            ("Ville", alert["ville"]), ("Pays", t.COUNTRIES.get(alert["pays"], alert["pays"])),
            ("Carte", t.label(t.CARDS, alert["type_carte"])), ("Transaction", alert["id_transaction"]),
            ("Assignée à", alert["assigne_nom"] or "Personne"), ("Version du modèle", alert["version_modele"]),
        ]  # fmt: skip
        st.html('<dl class="facts">' + "".join(f"<div><dt>{a}</dt><dd>{escape(str(b))}</dd></div>" for a, b in facts) + "</dl>")
        st.markdown("**Opérations précédentes du client**")
        if alert["operations_client"]:
            ops = pd.DataFrame(alert["operations_client"])
            view = pd.DataFrame(
                {
                    "Date": pd.to_datetime(ops["ts"]),
                    "Montant": ops["montant"],
                    "Catégorie": [t.label(t.CATEGORIES, c) for c in ops["categorie"]],
                    "Ville": ops["ville"],
                    "Pays": ops["pays"],
                    "Score": ops["score_risque"],
                }
            )
            st.dataframe(
                view, hide_index=True, width="stretch",
                column_config={
                    "Date": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
                    "Montant": st.column_config.NumberColumn(format="%.2f"),
                    "Score": st.column_config.NumberColumn(format="%.0f"),
                },
            )  # fmt: skip
        else:
            st.caption("Aucune opération antérieure de ce client dans les lots importés.")
    with log:
        if not alert["historique"]:
            st.caption("Aucune décision enregistrée pour cette alerte.")
        for e in alert["historique"]:
            change = (
                f"{t.STATUSES[e['ancien_statut']]} → {t.STATUSES[e['nouveau_statut']]}"
                if e["ancien_statut"] != e["nouveau_statut"]
                else "Commentaire"
            )
            st.html(
                f'<div class="log"><b>{change}</b> <span class="muted">par {escape(e["auteur"])}, le {t.when(e["date"])}</span>'
                f"<p>{escape(e['commentaire'])}</p></div>"
            )

    if client.can_operate():
        st.divider()
        comment = st.text_area(
            "Commentaire", key=f"comment-{alert['id']}-{len(alert['historique'])}", max_chars=2000, height=84,
            placeholder="Vérifications faites et raison de la décision",
            help="Requis pour confirmer ou écarter. Ne saisissez pas de donnée personnelle.",
        )  # fmt: skip
        actions = {
            "confirmee": ("Confirmer", "primary"), "ecartee": ("Écarter", "secondary"),
            "resolue": ("Marquer résolue", "primary"), "a_examiner": ("Rouvrir", "secondary"),
        }  # fmt: skip
        available = [s for s in actions if s in alert["transitions"]]
        for column, target in zip(st.columns(len(available) + 1), [*available, None], strict=True):
            if target is None:
                if column.button("Commenter", type="tertiary", width="stretch"):
                    if comment.strip():
                        save({"commentaire": comment}, "Commentaire ajouté")
                    else:
                        st.error("Écrivez un commentaire avant de l'ajouter.")
            elif column.button(actions[target][0], type=actions[target][1], width="stretch"):
                save({"statut": target, "commentaire": comment}, f"Alerte {alert['id']} : {t.STATUSES[target].lower()}")
        people = {None: "Personne"} | {p["id"]: p["nom"] for p in client.fetch("/users/assignables")}
        options = list(people)
        current = alert["assigne_a"] if alert["assigne_a"] in people else None
        assignee = st.selectbox(
            "Assignée à", options, index=options.index(current), format_func=people.get, key=f"assignee-{alert['id']}-{current}"
        )
        if assignee != current:
            save({"assigne_a": assignee}, f"Alerte {alert['id']} assignée à {people[assignee]}")
