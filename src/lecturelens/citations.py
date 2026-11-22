"""Format citations: timestamps and links to the right moment of a lecture video."""


def format_timestamp(seconds: float) -> str:
    """Format a time in seconds as M:SS, or H:MM:SS from one hour."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def youtube_url(video_id: str, seconds: float) -> str:
    """Link to a YouTube video that starts at the given time."""
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"
