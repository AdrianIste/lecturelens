import json

from lecturelens.evaluate_asr import load_whisper_text, wer_counts


def test_wer_counts_example_from_theory():
    counts = wer_counts("so this is game theory", "so this is a game fury")
    assert counts == {"ref_words": 5, "substitutions": 1, "deletions": 0, "insertions": 1}


def test_load_whisper_text_joins_segments(tmp_path):
    path = tmp_path / "lecture_01.json"
    data = {"segments": [{"text": "So this is Game Theory."}, {"text": "Okay?"}]}
    path.write_text(json.dumps(data), encoding="utf-8")

    assert load_whisper_text(path) == "So this is Game Theory. Okay?"
