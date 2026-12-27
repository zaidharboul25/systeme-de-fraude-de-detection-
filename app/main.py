"""Interface Streamlit : `streamlit run app/main.py`."""

import streamlit as st
from ui import client, theme

st.set_page_config(page_title="Vigie Fraude", page_icon=":material/shield:", layout="wide")
st.html(theme.CSS)


def login_page() -> None:
    st.html("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'] {display:none}</style>")
    left, right = st.columns([1.25, 1], gap="large", vertical_alignment="center")
    left.html(
        '<div class="panel"><div><h1>Examiner d\'abord ce qui compte</h1>'
        "<p>Vigie Fraude analyse les transactions importées, estime leur risque et prépare une file d'alertes "
        "expliquées. La décision reste celle de l'analyste.</p></div><div><div class='rows'>"
        + "".join(
            f"<div><span>{theme.LEVELS[k]}</span><u style='width:{w}%;background:{theme.LEVEL_COLORS[k]}'></u></div>"
            for k, w in (("critique", 100), ("eleve", 62), ("moyen", 34))
        )
        + "</div><small>Trois niveaux d'alerte, à traiter dans cet ordre.</small></div></div>"
    )
    with right:
        st.subheader("Connexion", anchor=False)
        if notice := st.session_state.pop("notice", None):
            st.info(notice)
        with st.form("login", border=False):
            email = st.text_input("Adresse e-mail", autocomplete="username")
            password = st.text_input("Mot de passe", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Se connecter", type="primary", width="stretch")
        if submitted:
            try:
                session = client.call("POST", "/auth/login", json={"email": email, "mot_de_passe": password})
            except client.ApiError as exc:
                st.error("Saisissez une adresse e-mail et un mot de passe valides." if exc.details else exc.message)
            else:
                st.session_state.update(token=session["access_token"], user=session["utilisateur"])
                st.rerun()


if "token" not in st.session_state:
    st.navigation([st.Page(login_page, title="Connexion")], position="hidden").run()
    st.stop()

role = client.user()["role"]
work = [st.Page("views/dashboard.py", title="Tableau de bord", icon=":material/monitoring:", default=True)]
work.append(st.Page("views/alerts.py", title="Alertes", icon=":material/notifications:"))
if client.can_operate():
    work.append(st.Page("views/imports.py", title="Import et analyse", icon=":material/upload_file:"))
    work.append(st.Page("views/assistant.py", title="Assistant", icon=":material/menu_book:"))
follow = [
    st.Page("views/pipeline.py", title="Pipeline", icon=":material/account_tree:"),
    st.Page("views/history.py", title="Historique", icon=":material/history:"),
    st.Page("views/model.py", title="Modèle", icon=":material/analytics:"),
]
if role == "administrateur":
    follow.append(st.Page("views/admin.py", title="Administration", icon=":material/settings:"))

page = st.navigation({"Travail": work, "Suivi": follow})
with st.sidebar:
    st.markdown(f"**{client.user()['nom']}**  \n{theme.ROLES[role]}")
    if st.button("Se déconnecter", icon=":material/logout:", width="stretch"):
        st.session_state.clear()
        st.rerun()
    st.caption("Les scores orientent l'examen. Ils ne prouvent pas une fraude.")
page.run()
