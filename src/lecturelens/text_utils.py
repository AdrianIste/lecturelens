"""Text-cleaning helpers."""


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace (spaces, tabs, newlines, nbsp) into a single space."""
    return " ".join(text.split())


def timestamp_to_seconds(timestamp: str) -> int:
    """Convert an "HH:MM:SS" timestamp into a number of seconds."""
    hours, minutes, seconds = timestamp.split(":")
    total_seconds = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    return total_seconds
