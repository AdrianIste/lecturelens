"""Answer a question about the lectures with Mistral, citing the retrieved passages."""

import argparse
import os
import time

from dotenv import load_dotenv
from mistralai.client import Mistral, errors

from lecturelens.citations import format_timestamp, youtube_url
from lecturelens.db import connect
from lecturelens.embeddings import load_model
from lecturelens.reranking import load_reranker, retrieve
from lecturelens.search import load_lectures

MODEL = "mistral-small-2603"
TEMPERATURE = 0.2
MAX_TOKENS = 600

SYSTEM_PROMPT = """\
You are LectureLens, an assistant for the Yale course ECON 159 Game Theory, taught by \
Ben Polak. Answer the user's question using only the lecture passages given in <passage> tags.

Rules:
- Base every statement on the passages. Do not add facts from your own knowledge.
- After each statement, cite its source with the citation of its passage, exactly as written \
in the passage tag, for example [Lecture 1, 36:20].
- If the passages do not contain the answer, say that the lectures provided do not cover it. \
Do not guess.
- The passages are automatic transcripts of spoken lectures: ignore filler words and \
small transcription errors.
- Answer in the language of the question, clearly and concisely."""


def citation(passage: dict) -> str:
    """Citation of a passage, such as [Lecture 1, 36:20]."""
    return f"[Lecture {passage['lecture']}, {format_timestamp(passage['start'])}]"


def build_user_prompt(question: str, passages: list[dict]) -> str:
    """Put the passages, each in a tagged block with its citation, before the question."""
    blocks = [
        f'<passage citation="{citation(passage)}">\n{passage["text"]}\n</passage>'
        for passage in passages
    ]
    return "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def complete_with_retry(client: Mistral, max_retries: int = 6, **kwargs):
    """Call the chat API, waiting longer and longer and retrying when rate limited (HTTP 429)."""
    for attempt in range(max_retries):
        try:
            return client.chat.complete(**kwargs)
        except errors.SDKError as err:
            if getattr(err, "status_code", None) != 429 or attempt == max_retries - 1:
                raise
            wait = 5 * 2**attempt
            print(f"Rate limited, retrying in {wait} s")
            time.sleep(wait)


def generate_answer(client: Mistral, question: str, passages: list[dict]) -> tuple[str, dict]:
    """Ask the LLM to answer from the passages. Return the answer and the token usage."""
    response = complete_with_retry(
        client,
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, passages)},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    usage = {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }
    return response.choices[0].message.content, usage


def mistral_client() -> Mistral:
    """Mistral client, with the API key read from the .env file."""
    load_dotenv()
    return Mistral(api_key=os.environ["MISTRAL_API_KEY"])


def answer_question(
    model, reranker, client: Mistral, question: str, k: int
) -> tuple[str, list[dict], dict]:
    """Retrieve the passages, then answer from them. Return the answer, passages and token usage."""
    with connect() as conn:
        passages = retrieve(conn, model, reranker, question, k)
    answer, usage = generate_answer(client, question, passages)
    return answer, passages, usage


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the Game Theory lectures.")
    parser.add_argument("question", help="the question to answer")
    parser.add_argument("-k", type=int, default=5, help="number of passages given to the LLM")
    args = parser.parse_args()

    client = mistral_client()
    lectures = load_lectures()
    model = load_model()
    reranker = load_reranker()

    answer, passages, usage = answer_question(model, reranker, client, args.question, args.k)

    print(answer)
    print("\nSources:")
    for passage in passages:
        lecture = lectures[passage["lecture"]]
        print(f"  {citation(passage)} {lecture['title']}")
        print(f"    {youtube_url(lecture['youtube_id'], passage['start'])}")
    print(f"\nTokens: {usage['input_tokens']} in, {usage['output_tokens']} out")


if __name__ == "__main__":
    main()
