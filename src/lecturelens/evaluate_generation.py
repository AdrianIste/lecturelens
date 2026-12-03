"""Measure answer quality on the evaluation questions, with a Mistral judge."""

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from mistralai.client import Mistral

from lecturelens.db import connect
from lecturelens.embeddings import MODEL_NAME, load_model
from lecturelens.evaluate_retrieval import QUESTIONS_PATH, first_relevant_rank, gold_spans
from lecturelens.generation import (
    MODEL,
    build_user_prompt,
    citation,
    complete_with_retry,
    generate_answer,
)
from lecturelens.reranking import RERANKER_NAME, load_reranker, retrieve

REPORT_PATH = Path("reports/generation_eval.json")
K = 5
JUDGE_MODEL = MODEL
SECONDS_BETWEEN_QUESTIONS = 15
CITATION_PATTERN = re.compile(r"\[Lecture \d+, \d+(?::\d{2}){1,2}\]")

JUDGE_PROMPT = """\
You grade answers produced by a question-answering assistant about a game theory course. You \
are given the lecture passages the assistant could use, the question, a reference answer \
written by a human, and the assistant's answer.

Grade the answer on three criteria:
- "correct": true if the answer gives the key information of the reference answer without \
contradicting it. Missing minor details is fine. If the reference answer says that the \
lectures do not cover the question, "correct" is true only if the assistant declines to answer.
- "faithful": true if every claim in the answer is supported by the passages. A refusal is \
faithful.
- "refused": true if the assistant says that the lectures or passages do not cover the question.

First explain your grading in one to three sentences, then give the grades. Reply with a JSON \
object with the keys "reasoning", "correct", "faithful" and "refused"."""


def extract_citations(answer: str) -> list[str]:
    """All citations of the form [Lecture N, M:SS] or [Lecture N, H:MM:SS] in an answer."""
    return CITATION_PATTERN.findall(answer)


def citation_check(answer: str, passages: list[dict]) -> dict:
    """Count the citations of an answer and check that each one matches a given passage."""
    cited = extract_citations(answer)
    allowed = {citation(passage) for passage in passages}
    return {"n_citations": len(cited), "citations_valid": all(c in allowed for c in cited)}


def rate(values: list) -> float | None:
    """Share of True among the values that are not None, or None if there are none."""
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None


def judge_answer(client: Mistral, question: dict, passages: list[dict], answer: str) -> dict:
    """Ask the judge to grade one answer. Return its reasoning and three boolean grades."""
    content = (
        f"{build_user_prompt(question['question'], passages)}\n\n"
        f"Reference answer: {question['answer']}\n\n"
        f"<answer>\n{answer}\n</answer>"
    )
    response = complete_with_retry(
        client,
        model=JUDGE_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": content},
        ],
    )
    try:
        verdict = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        verdict = {}
    return {key: verdict.get(key) for key in ("reasoning", "correct", "faithful", "refused")}


def main() -> None:
    load_dotenv()
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    model = load_model()
    reranker = load_reranker()
    rows = []

    with connect() as conn:
        for question in questions:
            passages = retrieve(conn, model, reranker, question["question"], K)
            answer, usage = generate_answer(client, question["question"], passages)
            verdict = judge_answer(client, question, passages, answer)
            spans = gold_spans(question)
            row = {
                "id": question["id"],
                "type": question["type"],
                "retrieved": bool(spans) and first_relevant_rank(passages, spans) is not None,
                **verdict,
                **citation_check(answer, passages),
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "answer": answer,
            }
            rows.append(row)
            print(
                f"{row['id']}: correct={row['correct']} faithful={row['faithful']} "
                f"refused={row['refused']} citations={row['n_citations']}"
            )
            time.sleep(SECONDS_BETWEEN_QUESTIONS)

    in_scope = [row for row in rows if row["type"] != "out_of_scope"]
    out_of_scope = [row for row in rows if row["type"] == "out_of_scope"]
    answered = [row for row in in_scope if not row["refused"]]
    summary = {
        "correct": rate([row["correct"] for row in in_scope]),
        "faithful": rate([row["faithful"] for row in in_scope]),
        "correct_when_retrieved": rate([row["correct"] for row in in_scope if row["retrieved"]]),
        "correct_when_not_retrieved": rate(
            [row["correct"] for row in in_scope if not row["retrieved"]]
        ),
        "wrongly_refused": rate([row["refused"] for row in in_scope]),
        "has_citation": rate([row["n_citations"] > 0 for row in answered]),
        "citations_valid": rate([row["citations_valid"] for row in answered]),
        "refused_out_of_scope": rate([row["refused"] for row in out_of_scope]),
    }

    print(f"\n{len(in_scope)} in-scope and {len(out_of_scope)} out-of-scope questions")
    for name, value in summary.items():
        print(f"  {name}: {'n/a' if value is None else f'{value:.2f}'}")
    total_in = sum(row["input_tokens"] for row in rows)
    total_out = sum(row["output_tokens"] for row in rows)
    print(f"Answer tokens: {total_in} in, {total_out} out (judge calls not included)")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": MODEL,
        "judge_model": JUDGE_MODEL,
        "embedding_model": MODEL_NAME,
        "reranker": RERANKER_NAME,
        "k": K,
        "summary": summary,
        "rows": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
