"""LectureLens web interface: ask a question, read the answer, watch the sources."""

import psycopg
import streamlit as st
from mistralai.client import errors

from lecturelens.citations import youtube_url
from lecturelens.embeddings import MODEL_NAME, load_model
from lecturelens.generation import MODEL, answer_question, citation, mistral_client
from lecturelens.reranking import RERANKER_NAME, load_reranker
from lecturelens.search import load_lectures

DEFAULT_K = 5
EXAMPLE_QUESTIONS = [
    "Why is it hard for firms to sustain a collusive agreement?",
    "What is a dominated strategy?",
    "How can communication help in a coordination game?",
    "What is an evolutionarily stable strategy?",
]

st.set_page_config(page_title="LectureLens", layout="wide")


@st.cache_resource(show_spinner="Loading the search models, this happens only once...")
def load_resources():
    """Load the embedding model, the reranker and the Mistral client, once for the whole app."""
    return load_model(), load_reranker(), mistral_client()


@st.cache_data
def lectures_by_number() -> dict:
    """Title and YouTube id of each lecture, read once from data/lectures.json."""
    return load_lectures()


def use_example(example: str) -> None:
    """Put an example question in the text box, and ask it at the next run."""
    st.session_state["question"] = example
    st.session_state["ask_example"] = True


st.title("LectureLens")
st.caption("Ask a question about Yale ECON 159 Game Theory, taught by Ben Polak in 2007.")

try:
    model, reranker, client = load_resources()
except KeyError:
    st.error("MISTRAL_API_KEY is missing: add it to the .env file, then restart the app.")
    st.stop()
lectures = lectures_by_number()

with st.sidebar:
    st.header("Settings")
    k = st.slider("Passages given to the LLM", min_value=3, max_value=10, value=DEFAULT_K)
    st.header("Try an example")
    for example in EXAMPLE_QUESTIONS:
        st.button(example, on_click=use_example, args=(example,))
    st.caption(f"Embeddings: {MODEL_NAME}  \nReranker: {RERANKER_NAME}  \nLLM: {MODEL}")

with st.form("question_form"):
    question = st.text_input(
        "Your question", key="question", placeholder="Why is it hard to sustain collusion?"
    )
    submitted = st.form_submit_button("Ask")

ask_example = st.session_state.get("ask_example", False)
st.session_state["ask_example"] = False

if (submitted or ask_example) and question.strip():
    try:
        with st.spinner("Searching the lectures and writing the answer..."):
            answer, passages, usage = answer_question(model, reranker, client, question, k)
    except psycopg.OperationalError:
        st.error("Cannot reach the database. Start it with `make db-up`, then ask again.")
        st.stop()
    except errors.SDKError as err:
        status = getattr(err, "status_code", "unknown")
        st.error(f"The Mistral API refused the request (HTTP {status}). Check the key and credit.")
        st.stop()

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
