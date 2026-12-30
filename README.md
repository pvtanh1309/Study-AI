# study-ai

Answers questions about study notes, with citations. It is the AI service behind
the "Ask AI" window in [studynote-docmost](https://github.com/pvtanh1309/studynote-docmost).

```text
Docmost server ── question ──────────────► /v1/queries ─► Claude CLI ─► search words
      │ searches pages and attachments the user may read
      └──────── question + passages ─────► /v1/answers ─► Claude CLI ─► cited answer
```

Docmost does the searching because it knows who may read what. This service
never opens the database.

## Run

Requires [uv](https://docs.astral.sh/uv/) and the
[Claude CLI](https://code.claude.com/docs), signed in on the same machine
(run `claude` once).

```sh
uv run uvicorn study_ai.main:app --port 8100
```

Then set `STUDY_AI_URL` for Docmost: `http://localhost:8100`, or
`http://host.docker.internal:8100` when Docmost runs in Docker Desktop.

| Variable | Default | Purpose |
|---|---|---|
| `STUDY_AI_SEARCH_MODEL` | `haiku` | Turns a question into search words |
| `STUDY_AI_ANSWER_MODEL` | `sonnet` | Writes the answer |

## Security

- For personal use on your own machine: it uses your own Claude login, so do not
  deploy it to a server or offer it to other people.
- It listens on 127.0.0.1 and refuses requests from browsers and unknown hosts.
- Claude runs without tools, MCP servers or user settings, because notes are
  untrusted text.
- The question and the matching passages are sent to Anthropic.

## Test

```sh
uv run pytest
uv run ruff check .
```
