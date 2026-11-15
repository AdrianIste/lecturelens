from lecturelens.chunking import build_chunks


def make_segments(bounds):
    return [{"start": s, "end": e, "text": f"text {s}-{e}"} for s, e in bounds]


def test_no_segments_gives_no_chunks():
    assert build_chunks([], target_seconds=60) == []


def test_short_lecture_gives_one_chunk():
    segments = make_segments([(0, 10), (10, 25)])
    assert build_chunks(segments, target_seconds=60) == [
        {"start": 0, "end": 25, "text": "text 0-10 text 10-25"}
    ]


def test_chunk_closes_once_target_is_reached():
    segments = make_segments([(0, 20), (20, 40), (40, 65), (65, 80), (80, 100)])
    chunks = build_chunks(segments, target_seconds=60)
    assert [(c["start"], c["end"]) for c in chunks] == [(0, 65), (65, 100)]
