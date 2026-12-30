import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .claude_cli import ClaudeError, ask_claude
from .prompts import (
    ANSWER_SYSTEM,
    QUERIES_SYSTEM,
    answer_prompt,
    parse_queries,
    queries_prompt,
)
from .schemas import AnswerRequest, AnswerResponse, QueriesRequest, QueriesResponse

SEARCH_MODEL = os.environ.get("STUDY_AI_SEARCH_MODEL", "haiku")
ANSWER_MODEL = os.environ.get("STUDY_AI_ANSWER_MODEL", "sonnet")

app = FastAPI(title="study-ai")
# Stops a website from reaching this service through a domain that resolves to 127.0.0.1
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "host.docker.internal"],
)


@app.middleware("http")
async def refuse_browsers(request: Request, call_next):
    # Only the Docmost server calls this API; browsers add Origin to every cross-site POST
    if "origin" in request.headers:
        return JSONResponse({"detail": "Browser requests are not allowed"}, 403)
    return await call_next(request)


@app.exception_handler(ClaudeError)
async def on_claude_error(_request: Request, error: ClaudeError) -> JSONResponse:
    return JSONResponse({"detail": error.message}, error.status)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Plain functions run in a thread pool, so waiting for the CLI does not block the server
@app.post("/v1/queries")
def create_queries(body: QueriesRequest) -> QueriesResponse:
    text = ask_claude(QUERIES_SYSTEM, queries_prompt(body.question, body.history), SEARCH_MODEL)
    return QueriesResponse(queries=parse_queries(text))


@app.post("/v1/answers")
def create_answer(body: AnswerRequest) -> AnswerResponse:
    prompt = answer_prompt(body.question, body.history, body.sources)
    return AnswerResponse(answer=ask_claude(ANSWER_SYSTEM, prompt, ANSWER_MODEL))
