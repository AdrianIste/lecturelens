import pytest

from lecturelens.bm25 import BM25Index, tokenize


def test_tokenize_lowercases_and_removes_punctuation_and_stopwords():
    assert tokenize("Why is the Cournot quantity higher?") == ["cournot", "quantity", "higher"]


def test_tokenize_keeps_numbers():
    assert tokenize("Lecture 12, V over 2") == ["lecture", "12", "v", "over", "2"]


DOCUMENTS = [
    "The Cournot quantity, the Cournot model.",
    "A game.",
    "Nash equilibrium in the Cournot game.",
]


def test_index_counts_the_words_of_each_document():
    index = BM25Index(DOCUMENTS)

    assert index.term_counts[0] == {"cournot": 2, "quantity": 1, "model": 1}
    assert index.term_counts[1]["game"] == 1
    assert index.term_counts[1]["cournot"] == 0


def test_index_measures_document_lengths():
    index = BM25Index(DOCUMENTS)

    assert index.lengths == [4, 1, 4]
    assert index.mean_length == 3


def test_idf_matches_the_formula():
    index = BM25Index(DOCUMENTS)

    assert index.idf["quantity"] == pytest.approx(0.981, abs=1e-3)
    assert index.idf["cournot"] == pytest.approx(0.470, abs=1e-3)


def test_rare_words_weigh_more_than_common_words():
    index = BM25Index(DOCUMENTS)

    assert index.idf["quantity"] > index.idf["cournot"]
    assert "bertrand" not in index.idf


def test_score_matches_the_formula():
    index = BM25Index(DOCUMENTS)
    query_words = {"cournot", "quantity"}

    assert index.score(query_words, 0) == pytest.approx(1.459, abs=1e-3)
    assert index.score(query_words, 1) == 0
    assert index.score(query_words, 2) == pytest.approx(0.409, abs=1e-3)


def test_score_ignores_words_absent_from_every_document():
    index = BM25Index(DOCUMENTS)

    assert index.score({"bertrand"}, 0) == 0


def test_more_occurrences_score_higher_but_with_saturation():
    index = BM25Index(["cournot game", "cournot cournot", "cournot " * 10])
    one, two, ten = (index.score({"cournot"}, i) for i in range(3))

    assert one < two < ten
    assert ten < 2 * two


def test_top_ranks_by_decreasing_score_and_leaves_out_zero_scores():
    index = BM25Index(DOCUMENTS)

    ranking = index.top("Why is the Cournot quantity higher?", k=5)

    assert [document for document, _score in ranking] == [0, 2]
    assert ranking[0][1] == pytest.approx(1.459, abs=1e-3)


def test_top_keeps_only_the_k_best():
    index = BM25Index(DOCUMENTS)

    assert [document for document, _score in index.top("cournot", k=1)] == [0]


def test_top_of_a_query_without_known_words_is_empty():
    index = BM25Index(DOCUMENTS)

    assert index.top("bertrand", k=5) == []
