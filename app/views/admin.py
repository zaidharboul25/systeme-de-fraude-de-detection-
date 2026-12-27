import pandas as pd
import streamlit as st
from ui import client
from ui import theme as t

t.header("Administration", "Configuration du score, comptes utilisateurs et journal d'audit.")
if message := st.session_state.pop("admin_notice", None):
    st.toast(message, icon=":material/check_circle:")


def submit(method: str, path: str, body: dict, message: str) -> None:
    try:
        client.call(method, path, json=body)
    except client.ApiError as exc:
        details = exc.details if isinstance(exc.details, list) else []
        st.error(exc.message + "".join(f"\n- {d['champ']} : {d['erreur']}" for d in details))
    else:
        st.session_state["admin_notice"] = message
        st.rerun()


config_tab, users_tab, audit_tab = st.tabs(["Score et modèle", "Utilisateurs", "Journal d'audit"])
with config_tab:
    data = client.fetch("/models/metrics")
    conf, versions = data["actif"], data["versions"]
    a, b = st.columns(2, gap="medium")
    with a.container(border=True, key="card-0-1", height="stretch"):
        st.subheader("Seuils et pondération", anchor=False)
        st.caption("Les changements s'appliquent aux prochaines analyses. Les alertes existantes ne changent pas.")
        with st.form("config", border=False):
            s = conf["seuils"]
            c1, c2, c3 = st.columns(3)
            medium = c1.number_input("Seuil moyen", 0.1, 100.0, float(s["moyen"]), 0.5, format="%.1f")
            high = c2.number_input("Seuil élevé", 0.1, 100.0, float(s["eleve"]), 0.5, format="%.1f")
            critical = c3.number_input("Seuil critique", 0.1, 100.0, float(s["critique"]), 0.5, format="%.1f")
            alpha = st.slider("Poids de la probabilité de fraude (alpha)", 0.0, 1.0, float(conf["alpha"]), 0.05)
            st.caption("Le reste du poids (bêta) revient au score d'anomalie.")
            if st.form_submit_button("Enregistrer", type="primary"):
                body = {"alpha": alpha, "seuils": {"moyen": medium, "eleve": high, "critique": critical}}
                submit("PATCH", "/models/config", body, "Configuration enregistrée")
        rec = conf["recommandation"]
        r = rec["seuils"]
        st.caption(
            f"Valeurs issues de la validation : {t.number(r['moyen'], 1)}, {t.number(r['eleve'], 1)}, {t.number(r['critique'], 1)}, "
            f"alpha {t.number(rec['alpha'], 2)}."
        )
        if conf["personnalisee"] and st.button("Rétablir ces valeurs"):
            submit("PATCH", "/models/config", {"reinitialiser": True}, "Valeurs recommandées rétablies")
    with b.container(border=True, key="card-0-2", height="stretch"):
        st.subheader("Version active", anchor=False)
        st.markdown(f"**{conf['version']}**, {t.label(t.MODELS, conf['modele'])}")
        names = {None: "Modèle local (DVC)"} | {
            v["numero"]: f"MLflow n° {v['numero']} : {v['version']}" + (f" ({', '.join(v['alias'])})" if v["alias"] else "")
            for v in versions
        }
        options = list(names)
        current = conf["numero_registre"] if conf["numero_registre"] in names else None
        choice = st.selectbox("Choisir une version", options, index=options.index(current), format_func=names.get)
        st.caption("Changer de version rétablit les seuils et la pondération propres à cette version.")
        if st.button("Activer cette version", disabled=choice == current):
            submit("PATCH", "/models/config", {"numero_registre": choice}, "Version activée")

with users_tab:
    users = client.fetch("/users")
    a, b = st.columns([1.5, 1], gap="medium")
    with a:
        st.dataframe(
            pd.DataFrame(
                {
                    "Nom": [u["nom"] for u in users],
                    "E-mail": [u["email"] for u in users],
                    "Rôle": [t.ROLES[u["role"]] for u in users],
                    "État": ["Actif" if u["actif"] else "Désactivé" for u in users],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        with st.container(border=True, key="card-0-3"):
            st.subheader("Modifier un compte", anchor=False)
            by_id = {u["id"]: u for u in users}
            uid = st.selectbox("Compte", list(by_id), format_func=lambda i: by_id[i]["email"])
            u = by_id[uid]
            with st.form(f"edit-{uid}", border=False):
                role = st.selectbox("Rôle", list(t.ROLES), list(t.ROLES).index(u["role"]), format_func=t.ROLES.get)
                enabled = st.toggle("Compte actif", u["actif"])
                password = st.text_input("Nouveau mot de passe", type="password", help="Laisser vide pour le conserver")
                if st.form_submit_button("Enregistrer les modifications", type="primary"):
                    body = {"role": role, "actif": enabled} | ({"mot_de_passe": password} if password else {})
                    submit("PATCH", f"/users/{uid}", body, "Compte mis à jour")
    with b.container(border=True, key="card-0-4"), st.form("create", border=False):
        st.subheader("Créer un compte", anchor=False)
        name = st.text_input("Nom")
        email = st.text_input("Adresse e-mail")
        new_role = st.selectbox("Rôle", list(t.ROLES), format_func=t.ROLES.get)
        secret = st.text_input("Mot de passe", type="password", help="10 caractères au minimum")
        if st.form_submit_button("Créer le compte", type="primary"):
            submit("POST", "/users", {"nom": name, "email": email, "role": new_role, "mot_de_passe": secret}, "Compte créé")

with audit_tab:
    actions = {
        "connexion": "Connexion", "connexion_refusee": "Connexion refusée", "creation_compte": "Création de compte",
        "modification_compte": "Modification de compte", "import": "Import", "analyse": "Analyse", "export": "Export",
        "traitement_alerte": "Traitement d'alerte", "configuration_modele": "Configuration du modèle", "purge": "Purge",
    }  # fmt: skip
    entries = client.fetch("/audit", limit=300)
    st.dataframe(
        pd.DataFrame(
            {
                "Date": pd.to_datetime([e["date"] for e in entries]),
                "Auteur": [e["auteur"] or "Système" for e in entries],
                "Action": [t.label(actions, e["action"]) for e in entries],
                "Détail": [", ".join(f"{k} : {v}" for k, v in e["detail"].items()) for e in entries],
            }
        ),
        hide_index=True, width="stretch", height=520, column_config={"Date": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm:ss")},
    )  # fmt: skip
    st.caption("Les 300 dernières actions. Le journal ne contient ni mot de passe ni donnée client.")
