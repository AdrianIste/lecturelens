"""LectureLens web interface: ask a question, read the answer, watch the sources."""

import streamlit as st

from lecturelens.embeddings import load_model
from lecturelens.generation import answer_question, mistral_client
from lecturelens.reranking import load_reranker

K = 5

st.set_page_config(page_title="LectureLens", layout="wide")


@st.cache_resource(show_spinner="Loading the search models")
def load_resources():
    """Load the embedding model, the reranker and the Mistral client, once for the whole app."""
    return load_model(), load_reranker(), mistral_client()


st.title("LectureLens")
st.caption("Ask a question about Yale ECON 159 Game Theory, taught by Ben Polak in 2007.")

model, reranker, client = load_resources()

with st.form("question_form"):
    question = st.text_input("Your question", placeholder="Why is it hard to sustain collusion?")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Searching the lectures and writing the answer"):
        answer, passages, usage = answer_question(model, reranker, client, question, K)

    st.subheader("Answer")
    st.markdown(answer)
    st.caption(f"{usage['input_tokens']} tokens in, {usage['output_tokens']} tokens out")
