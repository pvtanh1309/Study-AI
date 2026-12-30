from typing import Annotated, Literal

from pydantic import BaseModel, Field

Question = Annotated[str, Field(min_length=1, max_length=2_000)]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4_000)


class Source(BaseModel):
    id: int
    title: str = Field(max_length=1_000)
    text: str = Field(max_length=20_000)
    currently_open: bool = False


class QueriesRequest(BaseModel):
    question: Question
    history: list[Message] = Field(default=[], max_length=10)


class QueriesResponse(BaseModel):
    queries: list[str]


class AnswerRequest(QueriesRequest):
    sources: list[Source] = Field(min_length=1, max_length=12)


class AnswerResponse(BaseModel):
    answer: str
