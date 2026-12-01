import pytest

from lecturelens.chunking import _overlap_tail, build_chunks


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


def make_segment(start: float, end: float) -> dict:
    return {"start": start, "end": end, "text": f"{start:g}-{end:g}"}


CLOSED_CHUNK = [
    make_segment(0, 8),
    make_segment(8, 20),
    make_segment(20, 35),
    make_segment(35, 50),
    make_segment(50, 62),
]


def test_overlap_tail_keeps_the_segments_starting_in_the_last_seconds():
    assert _overlap_tail(CLOSED_CHUNK, 15) == [make_segment(50, 62)]
    assert _overlap_tail(CLOSED_CHUNK, 30) == [make_segment(35, 50), make_segment(50, 62)]


def test_overlap_tail_is_empty_without_overlap():
    assert _overlap_tail(CLOSED_CHUNK, 0) == []


TEN_SECOND_SEGMENTS = [make_segment(start, start + 10) for start in range(0, 100, 10)]


def chunk_times(chunks: list[dict]) -> list[tuple[float, float]]:
    return [(chunk["start"], chunk["end"]) for chunk in chunks]


def test_build_chunks_without_overlap_is_unchanged():
    chunks = build_chunks(TEN_SECOND_SEGMENTS, target_seconds=30)

    assert chunk_times(chunks) == [(0, 30), (30, 60), (60, 90), (90, 100)]


def test_build_chunks_with_overlap_repeats_the_end_of_the_previous_chunk():
    chunks = build_chunks(TEN_SECOND_SEGMENTS, target_seconds=30, overlap_seconds=10)

    assert chunk_times(chunks) == [(0, 30), (20, 50), (40, 70), (60, 90), (80, 100)]


def test_build_chunks_does_not_end_with_a_chunk_made_only_of_repeated_segments():
    segments = TEN_SECOND_SEGMENTS[:7]

    chunks = build_chunks(segments, target_seconds=30, overlap_seconds=10)

    assert chunk_times(chunks) == [(0, 30), (20, 50), (40, 70)]


def test_build_chunks_rejects_an_overlap_as_long_as_the_chunk():
    with pytest.raises(ValueError):
        build_chunks(TEN_SECOND_SEGMENTS, target_seconds=30, overlap_seconds=30)
