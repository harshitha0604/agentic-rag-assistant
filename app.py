"""Streamlit chat UI.  Run:  streamlit run app.py"""

import streamlit as st

from rag_assistant.graph import ask, default_app

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="📄")
st.title("📄 Agentic RAG Assistant")
st.caption("Ask questions about your documents. Answers cite their sources; the agent re-searches when retrieval misses.")


@st.cache_resource
def load_app():
    return default_app()


app = load_app()

if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).markdown(text)

if question := st.chat_input("Ask about your documents..."):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            result = ask(app, question)
        reply = result["answer"]
        if result.get("sources"):
            reply += "\n\n**Sources:** " + ", ".join(result["sources"])
        st.markdown(reply)
        with st.expander("How the agent got here"):
            for s in result["steps"]:
                st.write("• " + s)
    st.session_state.history += [("user", question), ("assistant", reply)]
