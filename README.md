# study-ai

Answers questions about study notes, with citations. It is the AI service behind
the "Ask AI" window in [studynote-docmost](https://github.com/pvtanh1309/studynote-docmost).

```text
Docmost server ── question ──────────────► /v1/queries ─► AI model ─► search words
      │ searches pages and attachments the user may read
      └──────── question + passages ─────► /v1/answers ─► AI model ─► cited answer
```

Docmost does the searching because it knows who may read what. This service
never opens the database.

## Run

Requires [uv](https://docs.astral.sh/uv/) and the
[Claude CLI](https://code.claude.com/docs), signed in on the same machine
(run `claude` once). The Codex CLI (`codex login`) and a Claude API key work too.

```sh
uv run uvicorn study_ai.main:app --port 8100
```

Then set `STUDY_AI_URL` for Docmost: `http://localhost:8100`, or
`http://host.docker.internal:8100` when Docmost runs in Docker Desktop.

| Variable | Default | Purpose |
|---|---|---|
| `STUDY_AI_SEARCH_MODEL` | `haiku` | Claude CLI model that turns a question into search words |
| `STUDY_AI_ANSWER_MODEL` | `sonnet` | Claude CLI model that answers when Docmost names none |

## Providers

Docmost chooses the provider with each request:

| Header | Value |
|---|---|
| `X-AI-Provider` | `claude-cli` (default), `codex-cli` or `anthropic-api` |
| `X-AI-Model` | Model for the answer, from `GET /v1/providers` |
| `X-AI-Key` | Claude API key, only for `anthropic-api`. It is never stored or logged |

## Security

- For personal use on your own machine: the CLIs use your own login, so do not
  deploy it to a server or offer it to other people.
- It listens on 127.0.0.1 and refuses requests from browsers and unknown hosts.
- Claude runs without tools, MCP servers or user settings, because notes are
  untrusted text. Codex cannot drop every tool, so the ones that read files, run
  commands or use the web are off and its sandbox is read-only.
- The question and the matching passages are sent to Anthropic, or to OpenAI with Codex.

## Test

```sh
uv run pytest
uv run ruff check .
```
