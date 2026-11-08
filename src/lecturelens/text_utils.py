"""Text-cleaning helpers."""

import re

SPEAKER_LABELS = ["Professor Ben Polak:", "Student:"]
FILLER_WORDS = {"um", "uh", "er", "ah", "hmm", "mm"}


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace (spaces, tabs, newlines, nbsp) into a single space."""
    return " ".join(text.split())


def timestamp_to_seconds(timestamp: str) -> int:
    """Convert an "HH:MM:SS" timestamp into a number of seconds."""
    hours, minutes, seconds = timestamp.split(":")
    total_seconds = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    return total_seconds


def normalize_for_wer(text: str) -> str:
    """Normalize a transcript so that only real word differences count in the WER."""
    for speaker in SPEAKER_LABELS:
        text = text.replace(speaker, " ")
    text = re.sub(r"\[[^\]]*\]", " ", text)

    text = text.replace("\u2019", "'")
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    words = text.split()
    not_filler_words = []
    for word in words:
        if word not in FILLER_WORDS:
            not_filler_words.append(word)
    return " ".join(not_filler_words)
