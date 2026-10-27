from pathlib import Path

import pytest

from lecturelens.download import download_file, parse_lecture_page

FIXTURE = Path(__file__).parent / "fixtures" / "lecture_01.html"


@pytest.fixture
def lecture() -> dict:
    return parse_lecture_page(FIXTURE.read_text(encoding="utf-8"))


def test_title(lecture):
    assert lecture["title"] == "Lecture 1 - Introduction: Five First Lessons"


def test_mp3_url(lecture):
    assert lecture["mp3_url"] == (
        "https://oyc.yale.edu/sites/default/files/courses/fall07/econ159/mp3/econ159_01_090507.mp3"
    )


def test_transcript_starts_with_first_paragraph(lecture):
    assert lecture["transcript"].startswith(
        "Professor Ben Polak: So this is Game Theory Economics 159."
    )


def test_transcript_ends_with_last_paragraph(lecture):
    assert lecture["transcript"].endswith("I'll see you on Monday.")


def test_transcript_excludes_end_marker_and_chapters(lecture):
    assert "[end of transcript]" not in lecture["transcript"]
    assert "Chapter 1. What Is Strategy?" not in lecture["transcript"]


def test_transcript_has_no_empty_paragraphs(lecture):
    paragraphs = lecture["transcript"].split("\n\n")
    assert all(paragraph.strip() for paragraph in paragraphs)


def test_youtube_id(lecture):
    assert lecture["youtube_id"] == "nM3rTU927io"


def test_chapters_count(lecture):
    assert len(lecture["chapters"]) == 9


def test_first_chapter(lecture):
    assert lecture["chapters"][0] == {"title": "What Is Strategy?", "start_seconds": 0}


def test_chapter_title_containing_a_colon(lecture):
    assert lecture["chapters"][1] == {
        "title": "Strategy: Where Does It Apply?",
        "start_seconds": 136,
    }


def test_last_chapter(lecture):
    assert lecture["chapters"][-1] == {"title": "Lesson Recap", "start_seconds": 4073}


def test_download_file_skips_existing_file(tmp_path):
    dest = tmp_path / "lecture_01.mp3"
    dest.write_bytes(b"already downloaded")

    download_file("https://example.invalid/lecture_01.mp3", dest)

    assert dest.read_bytes() == b"already downloaded"
