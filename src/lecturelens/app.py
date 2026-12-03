"""LectureLens web interface: ask a question, read the answer, watch the sources."""

import streamlit as st

from lecturelens.citations import youtube_url
from lecturelens.embeddings import load_model
from lecturelens.generation import answer_question, citation, mistral_client
from lecturelens.reranking import load_reranker
from lecturelens.search import load_lectures

K = 5

st.set_page_config(page_title="LectureLens", layout="wide")


@st.cache_resource(show_spinner="Loading the search models")
def load_resources():
    """Load the embedding model, the reranker and the Mistral client, once for the whole app."""
    return load_model(), load_reranker(), mistral_client()


@st.cache_data
def lectures_by_number() -> dict:
    """Title and YouTube id of each lecture, read once from data/lectures.json."""
    return load_lectures()


st.title("LectureLens")
st.caption("Ask a question about Yale ECON 159 Game Theory, taught by Ben Polak in 2007.")

model, reranker, client = load_resources()
lectures = lectures_by_number()
with st.form("question_form"):
    question = st.text_input("Your question", placeholder="Why is it hard to sustain collusion?")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Searching the lectures and writing the answer"):
        answer, passages, usage = answer_question(model, reranker, client, question, K)

    st.subheader("Answer")
    st.markdown(answer)
    st.caption(f"{usage['input_tokens']} tokens in, {usage['output_tokens']} tokens out")
    st.subheader("Sources")
    for passage in passages:
        lecture = lectures[passage["lecture"]]
        video_column, text_column = st.columns(2)
        with video_column:
            st.video(
                f"https://www.youtube.com/watch?v={lecture['youtube_id']}",
                start_time=int(passage["start"]),
            )
        with text_column:
            st.markdown(f"**{citation(passage)}** {lecture['title']}")
            st.write(passage["text"])
            st.link_button("Open on YouTube", youtube_url(lecture["youtube_id"], passage["start"]))
        st.divider()
