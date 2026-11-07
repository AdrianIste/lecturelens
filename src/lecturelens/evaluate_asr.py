"""Measure the word error rate (WER) of the Whisper transcripts against the official ones."""

import csv
import json
from pathlib import Path

import jiwer

from lecturelens.text_utils import normalize_for_wer

N_LECTURES = 24
OFFICIAL_DIR = Path("data/official_transcripts")
TRANSCRIPTS_DIR = Path("data/transcripts")
REPORT_PATH = Path("reports/asr_wer.csv")


def load_whisper_text(path: Path) -> str:
    """Read a Whisper transcript file and join its segments into a single text."""
    data = json.loads(path.read_text(encoding="utf-8"))
    texts = []
    for segment in data["segments"]:
        texts.append(segment["text"])
    return " ".join(texts)


def wer_counts(reference: str, hypothesis: str) -> dict:
    """Count the reference words and the substitutions, deletions and insertions."""
    output = jiwer.process_words(reference, hypothesis)
    ref_words = output.hits + output.substitutions + output.deletions
    return {
        "ref_words": ref_words,
        "substitutions": output.substitutions,
        "deletions": output.deletions,
        "insertions": output.insertions,
    }


def main() -> None:
    rows = []

    # 1. One row per lecture
    for n in range(1, N_LECTURES + 1):
        stem = f"lecture_{n:02d}"

        reference = normalize_for_wer((OFFICIAL_DIR / f"{stem}.txt").read_text(encoding="utf-8"))
        hypothesis = normalize_for_wer(load_whisper_text(TRANSCRIPTS_DIR / f"{stem}.json"))

        counts = wer_counts(reference, hypothesis)
        errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
        wer = errors / counts["ref_words"]

        rows.append(
            {
                "lecture": stem,
                "ref_words": counts["ref_words"],
                "substitutions": counts["substitutions"],
                "deletions": counts["deletions"],
                "insertions": counts["insertions"],
                "wer": round(wer, 4),
            }
        )
        print(f"{stem}: WER {wer:.1%}")

    # 2. Overall WER
    total_errors = sum(row["substitutions"] + row["deletions"] + row["insertions"] for row in rows)
    total_words = sum(row["ref_words"] for row in rows)
    print(f"Overall WER: {total_errors / total_words:.1%} on {total_words} words")

    # 3. CSV report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
