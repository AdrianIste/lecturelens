from types import SimpleNamespace

from lecturelens.transcribe import to_records


def test_to_records_strips_text_and_rounds_times():
    segments = [SimpleNamespace(start=0.0, end=4.3199999, text=" So this is Game Theory.")]
    assert to_records(segments) == [{"start": 0.0, "end": 4.32, "text": "So this is Game Theory."}]


def test_to_records_skips_empty_segments():
    segments = [
        SimpleNamespace(start=1.0, end=2.0, text="   "),
        SimpleNamespace(start=2.0, end=3.5, text=" Okay."),
    ]
    assert to_records(segments) == [{"start": 2.0, "end": 3.5, "text": "Okay."}]
