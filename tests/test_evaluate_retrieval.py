import pytest

from lecturelens.evaluate_retrieval import (
    first_relevant_rank,
    gold_spans,
    is_relevant,
    report_path_for,
    retrieval_metrics,
)

SPAN = {"lecture": 1, "start": 2136, "end": 2216}


def test_gold_spans_handles_the_three_formats():
    single = {"lecture": 1, "start": 2136, "end": 2216}
    multi = {"spans": [SPAN, {"lecture": 2, "start": 140, "end": 287}]}
    out_of_scope = {"lecture": None, "start": None, "end": None}
    assert gold_spans(single) == [SPAN]
    assert len(gold_spans(multi)) == 2
    assert gold_spans(out_of_scope) == []


def test_is_relevant_requires_overlap_in_the_same_lecture():
    assert is_relevant({"lecture": 1, "start": 2117, "end": 2180}, [SPAN])
    assert not is_relevant({"lecture": 1, "start": 2216, "end": 2280}, [SPAN])
    assert not is_relevant({"lecture": 2, "start": 2117, "end": 2180}, [SPAN])


def test_first_relevant_rank():
    results = [
        {"lecture": 5, "start": 3046, "end": 3107},
        {"lecture": 1, "start": 2180, "end": 2241},
    ]
    assert first_relevant_rank(results, [SPAN]) == 2
    assert first_relevant_rank(results[:1], [SPAN]) is None


def test_retrieval_metrics():
    metrics = retrieval_metrics([1, 3, None, 6], ks=(1, 5))
    assert metrics["hit@1"] == 0.25
    assert metrics["hit@5"] == 0.5
    assert metrics["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 6) / 4)


def test_report_path_depends_on_the_configuration():

    assert report_path_for(False, False).name == "retrieval_eval.json"
    assert report_path_for(False, True).name == "retrieval_eval_rerank.json"
    assert report_path_for(True, False).name == "retrieval_eval_hybrid.json"
    assert report_path_for(True, True).name == "retrieval_eval_hybrid_rerank.json"
