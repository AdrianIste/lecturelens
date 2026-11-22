"""Retrieve the lecture passages closest to a question."""

import argparse
import json
from pathlib import Path

from lecturelens.citations import format_timestamp, youtube_url
from lecturelens.db import connect
from lecturelens.embeddings import embed_query, load_model

LECTURES_PATH = Path("data/lectures.json")

SEARCH_CHUNKS = """
SELECT lecture, start_seconds, end_seconds, text, 1 - (embedding <=> %(query)s) AS similarity
FROM chunks
ORDER BY embedding <=> %(query)s
LIMIT %(k)s
"""


def load_lectures() -> dict[int, dict]:
    """Read the lecture metadata, indexed by lecture number."""
    lectures = json.loads(LECTURES_PATH.read_text(encoding="utf-8"))
    return {lecture["lecture"]: lecture for lecture in lectures}


def search(conn, model, question: str, k: int = 5) -> list[dict]:
    """Return the k chunks closest to the question, most similar first."""
    query = embed_query(model, question)
    rows = conn.execute(SEARCH_CHUNKS, {"query": query, "k": k}).fetchall()
    return [
        {"lecture": lecture, "start": start, "end": end, "text": text, "similarity": similarity}
        for lecture, start, end, text, similarity in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the Game Theory lectures.")
    parser.add_argument("question", help="the question to search for")
    parser.add_argument("-k", type=int, default=5, help="number of passages to return")
    args = parser.parse_args()

    lectures = load_lectures()
    model = load_model()

    with connect() as conn:
        results = search(conn, model, args.question, args.k)

    for rank, result in enumerate(results, start=1):
        lecture = lectures[result["lecture"]]
        timestamp = format_timestamp(result["start"])
        print(f"\n{rank}. [Lecture {result['lecture']}, {timestamp}] {lecture['title']}")
        print(f"   similarity {result['similarity']:.3f}")
        print(f"   {youtube_url(lecture['youtube_id'], result['start'])}")
        print(f"   {result['text'][:300]}...")


if __name__ == "__main__":
    main()
