"""The exact shape of every reply. FastAPI checks each reply against these before sending it."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


class Turn(BaseModel):
    """An earlier question and its answer, so "What about its price?" can be understood."""
    question: str = Field(max_length=500)
    answer: str = Field(max_length=2000)


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
    document_ids: list[str] = Field(min_length=1, max_length=50)
    history: list[Turn] = Field(default=[], max_length=5)


class Source(BaseModel):
    document: str
    place: str
    heading: str
    text: str
    highlight: str
    picture_id: str | None


class Picture(BaseModel):
    id: str
    document: str
    place: str


class Timings(BaseModel):
    understand_ms: float
    search_ms: float
    rerank_ms: float
    answer_ms: float
    check_ms: float


class Answer(BaseModel):
    found: bool
    mode: Literal["search", "ai", "quote", "summary", "outline"]  # the last two are about whole documents
    answer: str
    sources: list[Source]
    checked: bool | None  # did a second AI call confirm the answer? None when there was nothing to check
    searched: str  # the question in full, when it was rewritten
    problem: str  # why the AI could not answer, in simple words. Empty when nothing went wrong
    closest: Source | None  # shown as a hint when there is no clear answer
    pictures: list[Picture]
    timings: Timings


class DocumentInfo(BaseModel):
    id: str
    name: str
    status: Literal["processing", "ready", "failed"]
    error: str
    progress: int
    sample: bool


class Status(BaseModel):
    ai: bool
    search: Literal["full", "light"]
    max_file_mb: int
    max_documents: int
    file_types: list[str]
