"""E4: the care console. Run with:  streamlit run app.py

Offline: guard rails, then retrieval and the mock answerer with the configuration chosen in
outputs/rag_choice.json. No key or network is needed.
"""
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store

CHOICE = json.loads((Path(__file__).resolve().parent / "outputs" / "rag_choice.json").read_text(encoding="utf-8"))


@st.cache_resource
def get_store(strategy):
    """The chunk store is built once per process, not on every rerun."""
    return build_store(strategy)


st.title("Airtel Care Desk")
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked: " + decision
    else:
        reply = answer(get_store(CHOICE["strategy"]), question, CHOICE["k"], CHOICE["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "no answer"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.title("History")
for entry in st.session_state.history:
    st.sidebar.markdown("**%s** (%s)" % (entry["question"], entry["outcome"]))
    st.sidebar.divider()
