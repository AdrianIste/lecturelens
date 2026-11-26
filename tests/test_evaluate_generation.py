from lecturelens.evaluate_generation import citation_check, extract_citations, rate

PASSAGES = [
    {"lecture": 1, "start": 2117.0, "text": "..."},
    {"lecture": 1, "start": 2180.4, "text": "..."},
]


def test_extract_citations_finds_minutes_and_hours_formats():
    answer = "It is a prisoner's dilemma [Lecture 1, 36:20][Lecture 9, 1:07:53]."
    assert extract_citations(answer) == ["[Lecture 1, 36:20]", "[Lecture 9, 1:07:53]"]


def test_citation_check_accepts_citations_of_given_passages():
    answer = "Neither tidies [Lecture 1, 35:17], so the room stays messy [Lecture 1, 36:20]."
    assert citation_check(answer, PASSAGES) == {"n_citations": 2, "citations_valid": True}


def test_citation_check_rejects_an_invented_citation():
    answer = "Neither tidies [Lecture 4, 12:00]."
    assert citation_check(answer, PASSAGES) == {"n_citations": 1, "citations_valid": False}


def test_rate_ignores_none():
    assert rate([True, False, None, True]) == 2 / 3
    assert rate([]) is None
