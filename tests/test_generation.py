from contextlib import nullcontext

from lecturelens.generation import answer_question, build_user_prompt, citation

PASSAGES = [
    {"lecture": 1, "start": 2180.4, "text": "It's a prisoner's dilemma."},
    {"lecture": 5, "start": 3046.0, "text": "This is not a prisoner's dilemma."},
]


def test_citation():
    assert citation(PASSAGES[0]) == "[Lecture 1, 36:20]"


def test_build_user_prompt_tags_each_passage_with_its_citation():
    prompt = build_user_prompt("Why don't roommates clean?", PASSAGES)
    assert (
        "<passage citation=\"[Lecture 1, 36:20]\">\nIt's a prisoner's dilemma.\n</passage>"
        in prompt
    )
    assert '<passage citation="[Lecture 5, 50:46]">' in prompt


def test_build_user_prompt_ends_with_the_question():
    prompt = build_user_prompt("Why don't roommates clean?", PASSAGES)
    assert prompt.endswith("Question: Why don't roommates clean?")


def test_answer_question_retrieves_then_generates_from_the_passages(monkeypatch):
    passages = [{"lecture": 6, "start": 3859.0, "end": 3920.0, "text": "collusion"}]
    calls = {}

    def fake_retrieve(conn, model, reranker, question, k):
        calls["retrieve"] = (question, k)
        return passages

    def fake_generate_answer(client, question, given_passages):
        calls["generate"] = given_passages
        return "an answer", {"input_tokens": 10, "output_tokens": 2}

    monkeypatch.setattr("lecturelens.generation.connect", lambda: nullcontext())
    monkeypatch.setattr("lecturelens.generation.retrieve", fake_retrieve)
    monkeypatch.setattr("lecturelens.generation.generate_answer", fake_generate_answer)

    answer, used_passages, usage = answer_question(None, None, None, "Why?", 3)

    assert calls["retrieve"] == ("Why?", 3)
    assert calls["generate"] is passages
    assert answer == "an answer"
    assert used_passages is passages
    assert usage["output_tokens"] == 2
