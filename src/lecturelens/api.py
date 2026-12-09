"""LectureLens HTTP API: ask a question, get a cited answer and its sources as JSON."""

from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException
from mistralai.client import errors
from pydantic import BaseModel, Field

from lecturelens.citations import youtube_url
from lecturelens.embeddings import load_model
from lecturelens.generation import answer_question, citation, mistral_client
from lecturelens.reranking import load_reranker
from lecturelens.search import load_lectures


class AskRequest(BaseModel):
    """A question about the lectures."""

    question: str = Field(min_length=1, max_length=500, description="The question to answer.")
    k: int = Field(default=5, ge=1, le=10, description="Number of passages given to the LLM.")


class Source(BaseModel):
    """A lecture passage the answer is based on."""

    lecture: int
    title: str
    start: float
    end: float
    citation: str
    youtube_url: str
    text: str


class Usage(BaseModel):
    """Tokens used by the LLM to write the answer."""

    input_tokens: int
    output_tokens: int


class AskResponse(BaseModel):
    """A cited answer and the passages it comes from."""

    answer: str
    sources: list[Source]
    usage: Usage


def to_source(passage: dict, lectures: dict) -> Source:
    """Turn a retrieved passage into a Source, with its lecture title, citation and video link."""
    lecture = lectures[passage["lecture"]]
    return Source(
        lecture=passage["lecture"],
        title=lecture["title"],
        start=passage["start"],
        end=passage["end"],
        citation=citation(passage),
        youtube_url=youtube_url(lecture["youtube_id"], passage["start"]),
        text=passage["text"],
    )


resources: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models, the Mistral client and the lecture list once, when the server starts."""
    resources["model"] = load_model()
    resources["reranker"] = load_reranker()
    resources["client"] = mistral_client()
    resources["lectures"] = load_lectures()
    yield
    resources.clear()


app = FastAPI(
    title="LectureLens API",
    description="Answers questions about Yale ECON 159 Game Theory from the lecture videos.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Tell whether the server is running."""
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    """Answer a question from the lectures, with the passages the answer is based on."""
    try:
        answer, passages, usage = answer_question(
            resources["model"],
            resources["reranker"],
            resources["client"],
            request.question,
            request.k,
        )
    except psycopg.OperationalError as err:
        raise HTTPException(status_code=503, detail="The database is unavailable.") from err
    except errors.SDKError as err:
        raise HTTPException(
            status_code=502, detail="The LLM provider refused the request."
        ) from err

    return AskResponse(
        answer=answer,
        sources=[to_source(passage, resources["lectures"]) for passage in passages],
        usage=Usage(**usage),
    )
