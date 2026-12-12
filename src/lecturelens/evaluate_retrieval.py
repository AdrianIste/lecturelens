"""Measure retrieval quality on the evaluation questions: hit@k and MRR."""

import argparse
import json
from pathlib import Path

from lecturelens.bm25 import BM25Index
from lecturelens.db import connect
from lecturelens.embeddings import MODEL_NAME, load_model
from lecturelens.hybrid import hybrid_search, load_chunks
from lecturelens.langchain_rag import langchain_retrieve, load_retriever
from lecturelens.reranking import N_CANDIDATES, RERANKER_NAME, load_reranker, rerank
from lecturelens.search import search

QUESTIONS_PATH = Path("eval/questions.json")
REPORT_PATH = Path("reports/retrieval_eval.json")
KS = (1, 3, 5, 10, 20)
MAX_K = max(KS)


def gold_spans(question: dict) -> list[dict]:
    """Ground-truth spans of a question: its list of spans, its single span, or none."""
    if "spans" in question:
        return question["spans"]
    if question["lecture"] is None:
        return []
    return [{"lecture": question["lecture"], "start": question["start"], "end": question["end"]}]


def is_relevant(chunk: dict, spans: list[dict]) -> bool:
    """A chunk is relevant if it overlaps one of the spans, in the same lecture."""
    return any(
        chunk["lecture"] == span["lecture"]
        and chunk["start"] < span["end"]
        and chunk["end"] > span["start"]
        for span in spans
    )


def first_relevant_rank(results: list[dict], spans: list[dict]) -> int | None:
    """Rank (from 1) of the first relevant chunk in the results, or None if there is none."""
    for rank, chunk in enumerate(results, start=1):
        if is_relevant(chunk, spans):
            return rank
    return None


def retrieval_metrics(ranks: list[int | None], ks: tuple[int, ...] = KS) -> dict:
    """hit@k for each k, and the mean reciprocal rank (MRR)."""
    n = len(ranks)
    metrics = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    metrics["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return metrics


def report_path_for(hybrid: bool, rerank: bool) -> Path:
    """Report file of a configuration, e.g. reports/retrieval_eval_hybrid_rerank.json."""
    suffix = ("_hybrid" if hybrid else "") + ("_rerank" if rerank else "")
    return REPORT_PATH.with_name(f"retrieval_eval{suffix}.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="fuse the vector and BM25 rankings with RRF",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=f"rerank the top {N_CANDIDATES} chunks with {RERANKER_NAME}",
    )
    parser.add_argument(
        "--langchain",
        action="store_true",
        help="search with the LangChain version of the pipeline",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    model = load_model()
    reranker = load_reranker() if args.rerank else None
    retriever = load_retriever(k=MAX_K) if args.langchain else None
    search_name = "hybrid (vector + BM25, RRF)" if args.hybrid else "vector"
    reranker_name = RERANKER_NAME if args.rerank else None
    report_path = report_path_for(args.hybrid, args.rerank)
    if args.langchain:
        search_name = "LangChain (vector + reranker)"
        reranker_name = RERANKER_NAME
        report_path = REPORT_PATH.with_name("retrieval_eval_langchain.json")
    rows = []

    with connect() as conn:
        if args.hybrid:
            chunks = load_chunks(conn)
            index = BM25Index([chunk["text"] for chunk in chunks])

        for question in questions:
            text = question["question"]
            vector_ranking = search(conn, model, text, MAX_K)
            if args.hybrid:
                candidates = hybrid_search(conn, model, index, chunks, text, MAX_K)
            else:
                candidates = vector_ranking
            results = candidates if reranker is None else rerank(reranker, text, candidates, MAX_K)
            if retriever is not None:
                results = langchain_retrieve(retriever, text)
            spans = gold_spans(question)
            rows.append(
                {
                    "id": question["id"],
                    "type": question["type"],
                    "rank": first_relevant_rank(results, spans) if spans else None,
                    "top_similarity": round(vector_ranking[0]["similarity"], 3),
                }
            )

    in_scope = [row for row in rows if row["type"] != "out_of_scope"]
    out_of_scope = [row for row in rows if row["type"] == "out_of_scope"]
    overall = retrieval_metrics([row["rank"] for row in in_scope])

    print(f"{len(in_scope)} in-scope questions, embedding model {MODEL_NAME}")
    print(f"Search: {search_name}")
    print(f"Reranker: {reranker_name or 'none'}")
    for name, value in overall.items():
        print(f"  {name}: {value:.2f}")

    print("\nhit@5 by question type:")
    for question_type in sorted({row["type"] for row in in_scope}):
        group = [row["rank"] for row in in_scope if row["type"] == question_type]
        print(
            f"  {question_type}: {retrieval_metrics(group)['hit@5']:.2f} ({len(group)} questions)"
        )

    print("\nMean similarity of the top result:")
    for label, group in (("in scope", in_scope), ("out of scope", out_of_scope)):
        if group:
            mean = sum(row["top_similarity"] for row in group) / len(group)
            print(f"  {label}: {mean:.3f}")

    missed = [row["id"] for row in in_scope if row["rank"] is None or row["rank"] > 5]
    print(f"\nNot found in the top 5 ({len(missed)}): {', '.join(missed)}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "embedding_model": MODEL_NAME,
        "search": search_name,
        "reranker": reranker_name,
        "metrics": overall,
        "questions": rows,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
