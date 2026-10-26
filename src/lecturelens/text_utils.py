"""Text-cleaning helpers."""


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace (spaces, tabs, newlines, nbsp) into a single space."""
    return " ".join(text.split())
