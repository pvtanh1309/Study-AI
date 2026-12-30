"""Runs one prompt through the Claude CLI, using the login stored on this machine."""

import json
import logging
import os
import shutil
import subprocess
import tempfile
from threading import BoundedSemaphore

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 90
# Every call starts a process and uses the same subscription
_slots = BoundedSemaphore(2)


class ClaudeError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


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


def _to_error(result: str) -> ClaudeError:
    text = result.lower()
    if "limit" in text:
        return ClaudeError(429, "The Claude usage limit is reached. Try again later.")
    if any(word in text for word in ("log in", "login", "authenticat", "oauth")):
        return ClaudeError(503, "Claude is signed out. Run `claude` and sign in again.")
    return ClaudeError(502, "Claude could not answer. Try again.")


def ask_claude(system: str, prompt: str, model: str) -> str:
    executable = shutil.which("claude")
    if not executable:
        raise ClaudeError(503, "The Claude CLI is not installed.")

    if not _slots.acquire(timeout=TIMEOUT_SECONDS):
        raise ClaudeError(503, "Claude is busy. Try again in a moment.")
    try:
        # An empty folder keeps project files such as CLAUDE.md out of the prompt
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            process = subprocess.run(
                _command(executable, system, model),
                input=prompt,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                cwd=folder,
                env=_environment(),
                timeout=TIMEOUT_SECONDS,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except subprocess.TimeoutExpired as error:
        raise ClaudeError(504, "Claude took too long to answer.") from error
    except OSError as error:
        logger.error("Claude CLI did not start: %s", error)
        raise ClaudeError(503, "The Claude CLI could not start.") from error
    finally:
        _slots.release()

    try:
        output = json.loads(process.stdout)
        result = str(output.get("result") or "")
        failed = bool(output.get("is_error")) or process.returncode != 0
    except (ValueError, AttributeError):
        result, failed = process.stderr or process.stdout, True

    if failed or not result.strip():
        logger.error("Claude CLI failed (exit %s): %s", process.returncode, result[:300])
        raise _to_error(result)
    return result.strip()
