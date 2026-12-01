"""Check the LLM judge against hand grading, on a sample of answers."""

import json
import random
from pathlib import Path

from lecturelens.db import connect
from lecturelens.embeddings import load_model
from lecturelens.evaluate_generation import REPORT_PATH as GENERATION_REPORT_PATH
from lecturelens.evaluate_generation import K
from lecturelens.evaluate_retrieval import QUESTIONS_PATH
from lecturelens.generation import citation
from lecturelens.reranking import load_reranker, retrieve

VALIDATION_PATH = Path("reports/judge_validation.json")
N_RANDOM = 6
SEED = 0
CRITERIA = ("correct", "faithful")


def select_sample(rows: list[dict], seed: int = SEED) -> list[dict]:
    """Pick the answers to grade by hand: the tricky cases first, then a few at random."""
    in_scope = [row for row in rows if row["type"] != "out_of_scope"]
    out_of_scope = [row for row in rows if row["type"] == "out_of_scope"]

    picks = [row for row in in_scope if row["refused"] and row["correct"]][:1]
    picks += [row for row in out_of_scope if not row["refused"]]
    picks += [row for row in in_scope if not row["retrieved"] and row["correct"]][:5]
    picks += [row for row in in_scope if row["refused"] and row not in picks][:2]

    rest = [row for row in in_scope if row not in picks]
    picks += random.Random(seed).sample(rest, min(N_RANDOM, len(rest)))
    return picks


def ask_yes_no(prompt: str) -> bool:
    """Ask a yes/no question in the terminal until the answer is y or n."""
    while True:
        answer = input(prompt).strip().lower()
        if answer in ("y", "n"):
            return answer == "y"


def main() -> None:
    report = json.loads(GENERATION_REPORT_PATH.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions_by_id = {question["id"]: question for question in questions}
    sample = select_sample(report["rows"])
    model = load_model()
    reranker = load_reranker()
    results = []

    with connect() as conn:
        for i, row in enumerate(sample, start=1):
            question = questions_by_id[row["id"]]
            passages = retrieve(conn, model, reranker, question["question"], K)

            print("\n" + "=" * 80)
            print(f"[{i}/{len(sample)}] {row['id']} ({row['type']})")
            print(f"\nQUESTION: {question['question']}")
            print(f"\nREFERENCE ANSWER: {question['answer']}")
            print("\nPASSAGES GIVEN TO LECTURELENS:")
            for passage in passages:
                print(f"\n{citation(passage)}\n{passage['text']}")
            print(f"\nLECTURELENS ANSWER:\n{row['answer']}\n")

            mine = {criterion: ask_yes_no(f"{criterion}? [y/n] ") for criterion in CRITERIA}
            judge = {criterion: row[criterion] for criterion in CRITERIA}
            print(f"\nJudge: correct={judge['correct']} faithful={judge['faithful']}")
            print(f"Judge reasoning: {row['reasoning']}")
            results.append({"id": row["id"], "mine": mine, "judge": judge})

    disagreements = [
        (result["id"], criterion)
        for result in results
        for criterion in CRITERIA
        if result["mine"][criterion] != result["judge"][criterion]
    ]
    print(f"\n{len(disagreements)} disagreements out of {len(results) * len(CRITERIA)} decisions")
    for question_id, criterion in disagreements:
        print(f"  {question_id}: {criterion}")

    VALIDATION_PATH.write_text(
        json.dumps({"results": results, "disagreements": disagreements}, indent=2),
        encoding="utf-8",
    )
    print(f"\nResults written to {VALIDATION_PATH}")


if __name__ == "__main__":
    main()
