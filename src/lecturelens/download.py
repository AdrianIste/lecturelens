"""Download the Yale ECON 159 corpus: audio, YouTube IDs, titles and official transcripts."""

import requests

LECTURE_URL = "https://oyc.yale.edu/economics/econ-159/lecture-{n}"


def fetch_page(url: str) -> str:
    """Download a web page and return its HTML as a string."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def main() -> None:
    html = fetch_page(LECTURE_URL.format(n=1))
    print(f"Downloaded {len(html)} characters")


if __name__ == "__main__":
    main()
