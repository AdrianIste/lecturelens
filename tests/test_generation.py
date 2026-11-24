from lecturelens.generation import build_user_prompt, citation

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
