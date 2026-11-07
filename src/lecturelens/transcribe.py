"""Transcribe the lecture audio files with faster-whisper."""

import json
import time
from pathlib import Path

from faster_whisper import WhisperModel

AUDIO_DIR = Path("data/audio")
TRANSCRIPTS_DIR = Path("data/transcripts")
MODEL_NAME = "large-v3-turbo"
COMPUTE_TYPE = "float16"


def to_records(segments) -> list[dict]:
    """Convert faster-whisper segments into dicts with start, end and text."""
    records = []
    for segment in segments:
        text = segment.text.strip()
        if text == "":
            continue
        records.append(
            {"start": round(segment.start, 2), "end": round(segment.end, 2), "text": text}
        )
    return records


def transcribe_audio(model: WhisperModel, audio_path: Path) -> tuple[list[dict], float]:
    """Transcribe one audio file. Return its segments and the audio duration in seconds."""
    segments, info = model.transcribe(str(audio_path), language="en", vad_filter=True)
    return to_records(segments), info.duration


def main() -> None:
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(MODEL_NAME, device="cuda", compute_type=COMPUTE_TYPE)

    for audio_path in sorted(AUDIO_DIR.glob("lecture_*.mp3")):
        # 1. Output path
        out_path = TRANSCRIPTS_DIR / f"{audio_path.stem}.json"

        # 2. Skip lectures already transcribed
        if out_path.exists():
            print(f"Skipping {audio_path.stem}: already transcribed")
            continue

        # 3. Transcribe and measure the time
        start = time.perf_counter()
        records, duration = transcribe_audio(model, audio_path)
        elapsed = time.perf_counter() - start

        # 4. Write the JSON file
        result = {
            "audio": audio_path.name,
            "model": MODEL_NAME,
            "duration": round(duration, 1),
            "segments": records,
        }
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        # 5. Print a summary line
        print(
            f"{audio_path.stem}: {len(records)} segments, "
            f"{duration / 60:.0f} min of audio in {elapsed / 60:.1f} min "
            f"({duration / elapsed:.0f}x real time)"
        )


if __name__ == "__main__":
    main()
