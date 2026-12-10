import psycopg
import pytest
from fastapi.testclient import TestClient
from mistralai.client import errors
from pydantic import ValidationError

from lecturelens.api import AskRequest, app, resources, to_source


def test_ask_request_uses_five_passages_by_default():
    assert AskRequest(question="What is a Nash equilibrium?").k == 5


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "Why?", "k": 50}])
def test_ask_request_rejects_invalid_values(payload):
    with pytest.raises(ValidationError):
        AskRequest(**payload)


def test_to_source_adds_the_lecture_title_citation_and_video_link():
    passage = {
        "lecture": 6,
        "start": 4109.0,
        "end": 4170.0,
        "text": "collusion",
        "rerank_score": 6.2,
    }
    lectures = {6: {"title": "Lecture 6 - Nash Equilibrium", "youtube_id": "7oASpaBdDMs"}}

    source = to_source(passage, lectures)

    assert source.title == "Lecture 6 - Nash Equilibrium"
    assert source.citation == "[Lecture 6, 1:08:29]"
    assert source.youtube_url == "https://www.youtube.com/watch?v=7oASpaBdDMs&t=4109s"
    assert source.text == "collusion"


PASSAGE = {"lecture": 6, "start": 4109.0, "end": 4170.0, "text": "collusion", "rerank_score": 6.2}
LECTURES = {6: {"title": "Lecture 6 - Nash Equilibrium", "youtube_id": "7oASpaBdDMs"}}


class FakeMistralError(errors.SDKError):
    """A Mistral API error that can be created without an HTTP response."""

    def __init__(self):
        Exception.__init__(self, "refused")


def use_fake_answer_question(monkeypatch, fake):
    monkeypatch.setattr("lecturelens.api.answer_question", fake)
    for name in ("model", "reranker", "client"):
        monkeypatch.setitem(resources, name, None)
    monkeypatch.setitem(resources, "lectures", LECTURES)


def test_ask_returns_the_answer_and_the_formatted_sources(monkeypatch):
    def fake_answer_question(model, reranker, client, question, k):
        return "an answer", [PASSAGE], {"input_tokens": 10, "output_tokens": 2}

    use_fake_answer_question(monkeypatch, fake_answer_question)

    response = TestClient(app).post("/ask", json={"question": "Why is collusion hard?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "an answer"
    assert body["sources"][0]["citation"] == "[Lecture 6, 1:08:29]"
    assert "rerank_score" not in body["sources"][0]
    assert body["usage"] == {"input_tokens": 10, "output_tokens": 2}


def test_ask_rejects_an_invalid_request():
    response = TestClient(app).post("/ask", json={"question": "Why?", "k": 50})

    assert response.status_code == 422


def test_ask_answers_503_when_the_database_is_down(monkeypatch):
    def fake_answer_question(model, reranker, client, question, k):
        raise psycopg.OperationalError("connection refused")

    use_fake_answer_question(monkeypatch, fake_answer_question)

    response = TestClient(app).post("/ask", json={"question": "Why?"})

    assert response.status_code == 503


def test_ask_answers_502_when_mistral_refuses(monkeypatch):
    def fake_answer_question(model, reranker, client, question, k):
        raise FakeMistralError()

    use_fake_answer_question(monkeypatch, fake_answer_question)

    response = TestClient(app).post("/ask", json={"question": "Why?"})

    assert response.status_code == 502
