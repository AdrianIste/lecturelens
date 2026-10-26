"""Download the Yale ECON 159 corpus: audio, YouTube IDs, titles and official transcripts."""

from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from lecturelens.text_utils import normalize_whitespace

LECTURE_URL = "https://oyc.yale.edu/economics/econ-159/lecture-{n}"
BASE_URL = "https://oyc.yale.edu"


def fetch_page(url: str) -> str:
    """Download a web page and return its HTML as a string."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def parse_lecture_page(html: str) -> dict:
    """Extract the title, MP3 URL and YouTube ID from a lecture page."""
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("h2", class_="session-full__title")
    if title_tag is None:
        raise ValueError("Title not found")
    title = normalize_whitespace(title_tag.get_text())

    mp3_url_tag = soup.find("a", string="mp3")
    if mp3_url_tag is None:
        raise ValueError("MP3 URL not found")
    mp3_url = urljoin(BASE_URL, mp3_url_tag["href"])

    youtube_id_tag = soup.find("iframe", src=lambda s: s is not None and "youtube.com/embed/" in s)
    if youtube_id_tag is None:
        raise ValueError("Youtube ID not found")
    youtube_id = youtube_id_tag["src"].split("/embed/")[1]
    youtube_id = youtube_id.split("?")[0]

    return {"title": title, "mp3_url": mp3_url, "youtube_id": youtube_id}


def main() -> None:
    html = fetch_page(LECTURE_URL.format(n=1))
    print(f"Downloaded {len(html)} characters")


if __name__ == "__main__":
    main()
