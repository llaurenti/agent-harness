"""Subprocess adapter for the ai-memory CLI implementing MemoryPort."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from agent_harness.domain import DueReminder, HarnessError, MemoryHit

_SAVED_ID_RE = re.compile(r"^Saved\s+\w+:\s+(\S+)\s+->\s+(.+)$")


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


class AiMemoryCliAdapter:
    """Shells out to ai-memory binary with shell=False and optional dir/db overrides."""

    def __init__(
        self,
        binary: Path,
        *,
        memory_dir: Path | None = None,
        db_path: Path | None = None,
        timeout_seconds: int = 15,
    ) -> None:
        self._binary = binary
        self._memory_dir = memory_dir
        self._db_path = db_path
        self._timeout_seconds = timeout_seconds

    def _base_argv(self) -> list[str]:
        argv = [str(self._binary)]
        if self._memory_dir is not None:
            argv.extend(["--memory-dir", str(self._memory_dir)])
        if self._db_path is not None:
            argv.extend(["--db-path", str(self._db_path)])
        return argv

    def _invoke(self, sub_args: list[str], *, stdin_text: str | None = None) -> str:
        argv = [*self._base_argv(), *sub_args]
        child_env = {
            k: v for k, v in os.environ.items() if k != "ANTIGRAVITY_CSRF_TOKEN"
        }
        try:
            proc = subprocess.run(
                argv,
                input=stdin_text,
                env=child_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self._timeout_seconds,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise HarnessError(
                f"ai-memory timed out after {self._timeout_seconds}s ({sub_args[0]})."
            ) from None
        except FileNotFoundError:
            raise HarnessError(f"ai-memory binary not found: {self._binary}") from None
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise HarnessError(f"Failed to execute ai-memory ({self._binary}): {exc}") from None

        if proc.returncode != 0:
            err = " ".join(proc.stderr.strip().splitlines()) or "no stderr output"
            raise HarnessError(
                f"ai-memory {sub_args[0]} exited with code {proc.returncode}: {err}"
            )
        return proc.stdout

    @staticmethod
    def _parse_json_list(raw: str, *, context: str) -> list[dict[str, Any]]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"ai-memory {context} returned invalid JSON: {exc.msg}") from None
        if not isinstance(data, list):
            raise HarnessError(
                f"ai-memory {context} expected JSON list, got {type(data).__name__}."
            )
        result: list[dict[str, Any]] = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise HarnessError(
                    f"ai-memory {context} entry #{idx} is not a JSON object."
                )
            result.append(item)
        return result

    def due(self) -> list[DueReminder]:
        stdout = self._invoke(["due", "--json"])
        items = self._parse_json_list(stdout, context="due")
        reminders: list[DueReminder] = []
        for item in items:
            raw_tags = item.get("tags") or []
            tags = (
                tuple(str(t) for t in raw_tags if t is not None)
                if isinstance(raw_tags, list)
                else ()
            )
            reminders.append(
                DueReminder(
                    id=_as_str(item.get("id")),
                    title=_as_str(item.get("title")),
                    status=_as_str(item.get("status")),
                    deliver_at=_as_str(item.get("deliver_at")),
                    source_agent=_as_str(item.get("source_agent")),
                    tags=tags,
                    path=_as_str(item.get("path")),
                    body=_as_str(item.get("body")),
                )
            )
        return reminders

    def recall_sessions(self, query: str, limit: int) -> list[MemoryHit]:
        if limit <= 0 or not query.strip():
            return []
        stdout = self._invoke(
            ["recall", "--kind", "session", "--limit", str(limit), "--json", "--", query]
        )
        items = self._parse_json_list(stdout, context="recall")
        hits: list[MemoryHit] = []
        for item in items:
            raw_tags = item.get("tags") or []
            tags = tuple(str(t) for t in raw_tags if t is not None) if isinstance(raw_tags, list) else ()
            score_raw = item.get("score", 0.0)
            score = (
                float(score_raw)
                if isinstance(score_raw, (int, float)) and not isinstance(score_raw, bool)
                else 0.0
            )
            hits.append(
                MemoryHit(
                    id=_as_str(item.get("id")),
                    kind=_as_str(item.get("kind"), default="session"),
                    title=_as_str(item.get("title")),
                    tags=tags,
                    path=_as_str(item.get("path")),
                    snippet=_as_str(item.get("snippet")),
                    score=score,
                )
            )
        return hits

    def remember_session(
        self,
        *,
        title: str,
        body: str,
        tags: tuple[str, ...],
        source_agent: str,
        note_id: str | None = None,
    ) -> str:
        args = [
            "remember",
            "--kind=session",
            f"--title={title}",
            "--body=-",
            f"--source-agent={source_agent}",
        ]
        if tags:
            args.append(f"--tags={','.join(tags)}")
        if note_id:
            args.append(f"--id={note_id}")

        stdout = self._invoke(args, stdin_text=body).strip()
        for line in stdout.splitlines():
            match = _SAVED_ID_RE.match(line.strip())
            if match:
                return match.group(1)
        if note_id:
            return note_id
        return stdout or "saved-session"

    def remind(
        self,
        *,
        message_id: str,
        title: str,
        body: str,
        deliver_in: str,
        tags: tuple[str, ...],
        source_agent: str,
    ) -> str:
        args = [
            "remind",
            f"--id={message_id}",
            f"--title={title}",
            f"--in={deliver_in}",
            "--body=-",
            f"--source-agent={source_agent}",
        ]
        if tags:
            args.append(f"--tags={','.join(tags)}")
        stdout = self._invoke(args, stdin_text=body).strip()
        return stdout or message_id
