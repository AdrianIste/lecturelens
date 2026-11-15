"""Group the Whisper segments into chunks of about one minute."""

import json
from pathlib import Path

TRANSCRIPTS_DIR = Path("data/transcripts")
CHUNKS_PATH = Path("data/chunks.json")
TARGET_SECONDS = 60


def _make_chunk(segments: list[dict]) -> dict:
    """Build one chunk from its consecutive segments."""
    return {
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
        "text": " ".join(segment["text"] for segment in segments),
    }


def build_chunks(segments: list[dict], target_seconds: float = TARGET_SECONDS) -> list[dict]:
    """Group consecutive segments into chunks of at least target_seconds (the last may be shorter)."""
    chunks = []
    current = []

    for segment in segments:
        current.append(segment)
        duration = current[-1]["end"] - current[0]["start"]
        if duration >= target_seconds:
            chunks.append(_make_chunk(current))
            current = []

    if current:
        chunks.append(_make_chunk(current))

    return chunks


def main() -> None:
    all_chunks = []

    for path in sorted(TRANSCRIPTS_DIR.glob("lecture_*.json")):
        lecture = int(path.stem.split("_")[1])
        data = json.loads(path.read_text(encoding="utf-8"))

        for chunk in build_chunks(data["segments"]):
            chunk["lecture"] = lecture
            all_chunks.append(chunk)

    CHUNKS_PATH.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    n_chunks = len(all_chunks)
    mean_seconds = sum((chunk["end"] - chunk["start"]) for chunk in all_chunks) / n_chunks
    mean_words = sum(len(chunk["text"].split()) for chunk in all_chunks) / n_chunks
    print(f"{n_chunks} chunks, {mean_seconds:.1f} s and {mean_words:.0f} words on average")


if __name__ == "__main__":
    main()
