import streamlit as st
from ui import client
from ui import theme as t

t.header("Assistant documentaire", "Posez une question sur les procédures. Les réponses citent la documentation interne.")
EXAMPLES = [
    "Quels points vérifier pour examiner une alerte ?",
    "Comment reconnaître un test de carte ?",
    "Quand écarter une alerte ?",
]

messages = st.session_state.setdefault("chat", [])
c1, c2 = st.columns([1.4, 1], vertical_alignment="bottom")
queue = client.fetch("/alerts", statut=["a_examiner"], limit=30)["alertes"]
names = {None: "Aucune"} | {
    a["id"]: f"Alerte {a['id']}, {t.LEVELS[a['niveau']].lower()}, {t.number(a['montant'])} MAD" for a in queue
}
alert_id = c1.selectbox(
    "Alerte concernée", list(names), format_func=names.get,
    help="Ajoute la catégorie, le canal et les facteurs de l'alerte à la recherche, sans identifiant client.",
)  # fmt: skip
if messages and c2.button("Effacer la conversation"):
    messages.clear()
    st.rerun()

question = st.chat_input("Votre question", max_chars=500)
if not messages and not question:
    for column, example in zip(st.columns(3), EXAMPLES, strict=True):
        if column.button(example, width="stretch"):
            question = example

if question:
    messages.append({"role": "user", "text": question})
    try:
        with st.spinner("Recherche dans la documentation"):
            answer = client.call("POST", "/assistant/query", json={"question": question, "alerte_id": alert_id})
        messages.append({"role": "assistant", "text": answer["reponse"], "sources": answer["sources"]})
    except client.ApiError as exc:
        text = "Votre question doit compter au moins 5 caractères." if exc.details else exc.message
        messages.append({"role": "assistant", "text": text, "sources": []})

for m in messages:
    with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/menu_book:"):
        st.markdown(m["text"])
        if m.get("sources"):
            with st.expander(f"Sources ({len(m['sources'])})"):
                for s in m["sources"]:
                    st.markdown(f"**[{s['reference']}] {s['document']}, {s['section']}**  \n{s['extrait']}")
st.caption("L'assistant ne détermine pas si une opération est frauduleuse. Ne saisissez pas de donnée personnelle.")
