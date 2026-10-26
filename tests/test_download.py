from pathlib import Path

import pytest

from lecturelens.download import parse_lecture_page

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


def test_youtube_id(lecture):
    assert lecture["youtube_id"] == "nM3rTU927io"
