"""LectureLens web interface: a client of the LectureLens API."""

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
REQUEST_TIMEOUT_SECONDS = 180
DEFAULT_K = 5
EXAMPLE_QUESTIONS = [
    "Why is it hard for firms to sustain a collusive agreement?",
    "What is a dominated strategy?",
    "How can communication help in a coordination game?",
    "What is an evolutionarily stable strategy?",
]
ERROR_MESSAGES = {
    422: "The question is invalid: it must contain 1 to 500 characters.",
    502: "The Mistral API refused the request. Check the API key and credit.",
    503: "The database is unavailable. Start it with `docker compose up -d`.",
}

st.set_page_config(page_title="LectureLens", layout="wide")


def ask_api(question: str, k: int) -> dict:
    """Send the question to the LectureLens API and return its JSON answer."""
    response = requests.post(
        f"{API_URL}/ask",
        json={"question": question, "k": k},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def use_example(example: str) -> None:
    """Put an example question in the text box, and ask it at the next run."""
    st.session_state["question"] = example
    st.session_state["ask_example"] = True


st.title("LectureLens")
st.caption("Ask a question about Yale ECON 159 Game Theory, taught by Ben Polak in 2007.")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Passages given to the LLM", min_value=3, max_value=10, value=DEFAULT_K)
    st.header("Try an example")
    for example in EXAMPLE_QUESTIONS:
        st.button(example, on_click=use_example, args=(example,))
    st.caption(f"Answers come from the LectureLens API at {API_URL}")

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
            result = ask_api(question, k)
    except requests.ConnectionError:
        st.error(f"Cannot reach the LectureLens API at {API_URL}. Is it running?")
        st.stop()
    except requests.HTTPError as err:
        status = err.response.status_code
        st.error(ERROR_MESSAGES.get(status, f"The API returned an error (HTTP {status})."))
        st.stop()

    st.subheader("Answer")
    st.markdown(result["answer"])
    usage = result["usage"]
    st.caption(f"{usage['input_tokens']} tokens in, {usage['output_tokens']} tokens out")

    st.subheader("Sources")
    for source in result["sources"]:
        video_column, text_column = st.columns(2)
        with video_column:
            st.video(source["youtube_url"], start_time=int(source["start"]))
        with text_column:
            st.markdown(f"**{source['citation']}** {source['title']}")
            st.write(source["text"])
            st.link_button("Open on YouTube", source["youtube_url"])
        st.divider()
