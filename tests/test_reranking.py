from lecturelens.reranking import rerank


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
