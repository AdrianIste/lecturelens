from lecturelens.validate_judge import select_sample


def make_row(id_, type_="explanation", correct=True, refused=False, retrieved=True):
    return {
        "id": id_,
        "type": type_,
        "correct": correct,
        "refused": refused,
        "retrieved": retrieved,
    }


def test_select_sample_picks_the_tricky_cases_first():
    rows = [
        make_row("partial", refused=True),
        make_row("oos_answered", type_="out_of_scope", refused=False),
        make_row("not_retrieved", retrieved=False),
        make_row("oos_refused", type_="out_of_scope", refused=True),
    ] + [make_row(f"q{i}") for i in range(10)]

    ids = [row["id"] for row in select_sample(rows)]

    assert ids[:3] == ["partial", "oos_answered", "not_retrieved"]
    assert "oos_refused" not in ids
    assert len(ids) == len(set(ids))
