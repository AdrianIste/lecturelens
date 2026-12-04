"""LectureLens HTTP API: ask a question, get a cited answer and its sources as JSON."""

from fastapi import FastAPI

app = FastAPI(
    title="LectureLens API",
    description="Answers questions about Yale ECON 159 Game Theory from the lecture videos.",
)


@app.get("/health")
def health() -> dict:
    """Tell whether the server is running."""
    return {"status": "ok"}
