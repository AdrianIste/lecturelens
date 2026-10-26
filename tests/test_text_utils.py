from lecturelens.text_utils import normalize_whitespace, timestamp_to_seconds


def test_collapses_newlines_and_tabs():
    raw = "\n\t\t\tLecture 1\n\t\t\t-\n\t\t\tIntroduction: Five First Lessons\n\t\t"
    assert normalize_whitespace(raw) == "Lecture 1 - Introduction: Five First Lessons"


def test_replaces_non_breaking_space():
    # "\xa0" is the non-breaking space that BeautifulSoup produces from &nbsp;
    assert normalize_whitespace("Professor Ben Polak:\xa0So this is") == (
        "Professor Ben Polak: So this is"
    )


def test_only_whitespace_gives_empty_string():
    assert normalize_whitespace("   \n\t ") == ""


def test_timestamp_to_seconds_zero():
    assert timestamp_to_seconds("00:00:00") == 0


def test_timestamp_to_seconds_minutes_and_seconds():
    assert timestamp_to_seconds("00:02:16") == 136


def test_timestamp_to_seconds_with_hours():
    assert timestamp_to_seconds("01:07:53") == 4073
