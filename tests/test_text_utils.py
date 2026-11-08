from lecturelens.text_utils import normalize_for_wer, normalize_whitespace, timestamp_to_seconds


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


def test_normalize_for_wer_removes_speaker_labels():
    assert normalize_for_wer("Professor Ben Polak: So. Student: Okay.") == "so okay"


def test_normalize_for_wer_removes_bracketed_annotations():
    assert normalize_for_wer("I chose [inaudible] Alpha") == "i chose alpha"


def test_normalize_for_wer_removes_punctuation_but_keeps_apostrophes():
    text = "There is a form--we'll talk about it--about the videoing."
    assert normalize_for_wer(text) == "there is a form we'll talk about it about the videoing"


def test_normalize_for_wer_unifies_curly_apostrophes():
    assert normalize_for_wer("you\u2019re here") == "you're here"


def test_normalize_for_wer_removes_filler_words():
    assert normalize_for_wer("Um, so, uh, what is a game?") == "so what is a game"


def test_whisper_and_official_versions_match_after_normalization():
    official = "Professor Ben Polak: So this is Game Theory Economics 159."
    whisper = "So this is Game Theory, Economics 159."
    assert normalize_for_wer(official) == normalize_for_wer(whisper)
