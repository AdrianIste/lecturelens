from lecturelens.reranking import rerank, retrieve


class FakeReranker:
    """Gives each pair a score equal to the length of the passage text."""

    def predict(self, pairs):
        return [len(text) for _question, text in pairs]


def test_rerank_sorts_by_score_and_keeps_the_k_best():
    passages = [{"text": "ab"}, {"text": "abcd"}, {"text": "a"}, {"text": "abc"}]

    result = rerank(FakeReranker(), "question", passages, k=2)

    assert [passage["text"] for passage in result] == ["abcd", "abc"]
    assert [passage["rerank_score"] for passage in result] == [4.0, 3.0]


def test_rerank_does_not_modify_the_input_passages():
    passages = [{"text": "ab"}]

    rerank(FakeReranker(), "question", passages, k=1)

    assert passages == [{"text": "ab"}]


def test_rerank_of_no_passages_is_empty():
    assert rerank(FakeReranker(), "question", [], k=5) == []


def test_retrieve_reranks_the_candidates_and_keeps_the_k_best(monkeypatch):
    candidates = [{"text": "a"}, {"text": "abcd"}, {"text": "abc"}]
    requested = {}

    def fake_search(conn, model, question, k):
        requested["k"] = k
        return candidates

    monkeypatch.setattr("lecturelens.reranking.search", fake_search)

    results = retrieve(None, None, FakeReranker(), "question", k=2)

    assert requested["k"] == 20
    assert [passage["text"] for passage in results] == ["abcd", "abc"]
