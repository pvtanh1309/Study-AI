"""Runs one prompt through the Claude CLI, using the login stored on this machine."""

import json
import logging
import os
import tempfile

from .errors import cli_error
from .process import find, run_cli

logger = logging.getLogger(__name__)

NAME = "Claude Code"


def _environment() -> dict[str, str]:
    # An API key or another endpoint in the environment would replace the subscription login
    return {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(("ANTHROPIC_", "CLAUDECODE", "CLAUDE_CODE_"))
        or name.upper() in ("CLAUDE_CODE_GIT_BASH_PATH", "CLAUDE_CODE_OAUTH_TOKEN")
    }


def _command(executable: str, system: str, model: str) -> list[str]:
    return [
        executable,
        "-p",
        "--model",
        model,
        # Notes are untrusted text, so Claude gets nothing it could act with
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--system-prompt",
        system,
    ]


def ask_claude(system: str, prompt: str, model: str) -> str:
    executable = find(NAME, "claude")
    # An empty folder keeps project files such as CLAUDE.md out of the prompt
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        code, stdout, stderr = run_cli(
            NAME, _command(executable, system, model), prompt, folder, _environment()
        )

    try:
        output = json.loads(stdout)
        result = str(output.get("result") or "")
        failed = bool(output.get("is_error")) or code != 0
    except (ValueError, AttributeError):
        result, failed = stderr or stdout, True

    if failed or not result.strip():
        logger.error("Claude CLI failed (exit %s): %s", code, result[:300])
        raise cli_error(NAME, "claude", result)
    return result.strip()
