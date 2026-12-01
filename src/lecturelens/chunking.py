"""Group the Whisper segments into chunks of a given duration, with an optional overlap."""

import argparse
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


def _overlap_tail(segments: list[dict], overlap_seconds: float) -> list[dict]:
    """The last segments of a chunk that start within overlap_seconds of its end."""
    if overlap_seconds <= 0:
        return []
    limit = segments[-1]["end"] - overlap_seconds
    return [segment for segment in segments if segment["start"] >= limit]


def build_chunks(
    segments: list[dict],
    target_seconds: float = TARGET_SECONDS,
    overlap_seconds: float = 0,
) -> list[dict]:
    """Group consecutive segments into chunks; each chunk repeats the end of the previous one."""
    if not 0 <= overlap_seconds < target_seconds:
        raise ValueError("overlap_seconds must be at least 0 and less than target_seconds")

    chunks = []
    current = []
    has_new_segment = False

    for segment in segments:
        current.append(segment)
        has_new_segment = True
        duration = current[-1]["end"] - current[0]["start"]
        if duration >= target_seconds:
            chunks.append(_make_chunk(current))
            current = _overlap_tail(current, overlap_seconds)
            has_new_segment = False

    if has_new_segment:
        chunks.append(_make_chunk(current))

    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seconds",
        type=float,
        default=TARGET_SECONDS,
        help="target duration of a chunk, in seconds",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0,
        help="seconds of the previous chunk repeated at the start of the next one",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_chunks = []

    for path in sorted(TRANSCRIPTS_DIR.glob("lecture_*.json")):
        lecture = int(path.stem.split("_")[1])
        data = json.loads(path.read_text(encoding="utf-8"))

        for chunk in build_chunks(data["segments"], args.seconds, args.overlap):
            chunk["lecture"] = lecture
            all_chunks.append(chunk)

    CHUNKS_PATH.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    n_chunks = len(all_chunks)
    mean_seconds = sum((chunk["end"] - chunk["start"]) for chunk in all_chunks) / n_chunks
    mean_words = sum(len(chunk["text"].split()) for chunk in all_chunks) / n_chunks
    print(f"Chunks of {args.seconds:g} s with {args.overlap:g} s of overlap")
    print(f"{n_chunks} chunks, {mean_seconds:.1f} s and {mean_words:.0f} words on average")


if __name__ == "__main__":
    main()
