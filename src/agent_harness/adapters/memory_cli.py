"""Subprocess CLI adapter implementing MemoryPort over the agent-memory CLI."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_harness.domain import (
    HarnessError,
    MemoryDocument,
    MemoryHit,
    MemoryPutReceipt,
)


def _as_str(value: Any, default: str = "") -> str:
    return default if value is None else str(value)


def _as_tags(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(t) for t in value if t is not None)


class AgentMemoryCliAdapter:
    """Shells out to `agent-memory` with `shell=False`, `--json`, and scoped flags."""

    def __init__(
        self,
        binary: Path,
        *,
        vault_path: Path | None = None,
        index_path: Path | None = None,
        timeout_seconds: int = 15,
    ) -> None:
        self._binary = binary
        self._vault_path = vault_path
        self._index_path = index_path
        self._timeout_seconds = timeout_seconds

    def _base_argv(self) -> list[str]:
        argv = [str(self._binary)]
        if self._vault_path is not None:
            argv.extend(["--vault", str(self._vault_path)])
        if self._index_path is not None:
            argv.extend(["--index", str(self._index_path)])
        return argv

    def _invoke_json(self, sub_args: list[str], *, stdin_text: str | None = None) -> dict[str, Any]:
        argv = [*self._base_argv(), "--json", *sub_args]
        child_env = {k: v for k, v in os.environ.items() if k != "ANTIGRAVITY_CSRF_TOKEN"}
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
                f"agent-memory timed out after {self._timeout_seconds}s ({sub_args[0]})."
            ) from None
        except FileNotFoundError:
            raise HarnessError(f"agent-memory binary not found: {self._binary}") from None
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise HarnessError(f"Failed to execute agent-memory ({self._binary}): {exc}") from None

        if proc.returncode != 0:
            err = " ".join(proc.stderr.strip().splitlines()) or "no stderr output"
            raise HarnessError(f"agent-memory {sub_args[0]} exited with code {proc.returncode}: {err}")
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"agent-memory {sub_args[0]} returned invalid JSON: {exc.msg}") from None
        if not isinstance(data, dict):
            raise HarnessError(f"agent-memory {sub_args[0]} returned non-object JSON payload.")
        return data

    def search(
        self,
        query: str,
        *,
        limit: int,
        read_scopes: tuple[str, ...],
        namespace: str | None = None,
        kind: str | None = None,
        tags: tuple[str, ...] = (),
        min_bm25: float | None = None,
        min_cosine: float | None = None,
    ) -> list[MemoryHit]:
        if limit <= 0 or not query.strip():
            return []
        args: list[str] = ["search", "--limit", str(limit)]
        for scope in read_scopes:
            args.extend(["--read-scope", scope])
        if namespace:
            args.extend(["--namespace", namespace])
        if kind:
            args.extend(["--kind", kind])
        for tag in tags:
            args.append(f"--tag={tag}")
        if min_bm25 is not None:
            args.extend(["--min-bm25", str(min_bm25)])
        if min_cosine is not None:
            args.extend(["--min-cosine", str(min_cosine)])
        args.extend(["--", query])

        data = self._invoke_json(args)
        raw_hits = data.get("hits")
        if not isinstance(raw_hits, list):
            raise HarnessError("agent-memory search response missing 'hits' list.")
        hits: list[MemoryHit] = []
        for idx, item in enumerate(raw_hits):
            if not isinstance(item, dict):
                raise HarnessError(f"agent-memory search hit #{idx} is not an object.")
            cc = item.get("claim_check") if isinstance(item.get("claim_check"), dict) else {}
            score_raw = item.get("score", 0.0)
            score = float(score_raw) if isinstance(score_raw, (int, float)) and not isinstance(score_raw, bool) else 0.0
            hits.append(
                MemoryHit(
                    uri=_as_str(cc.get("uri") or item.get("uri")),
                    sha256=_as_str(cc.get("sha256") or item.get("sha256")),
                    kind=_as_str(item.get("kind"), default="note"),
                    title=_as_str(item.get("title")),
                    tags=_as_tags(item.get("tags")),
                    snippet=_as_str(item.get("snippet")),
                    score=score,
                )
            )
        return hits

    def put(
        self,
        *,
        uri: str,
        kind: str,
        title: str,
        body: str,
        author: str,
        write_scopes: tuple[str, ...],
        tags: tuple[str, ...] = (),
        trace_id: str = "",
        envelope_id: str = "",
        source_uris: tuple[str, ...] = (),
        create_only: bool = False,
    ) -> MemoryPutReceipt:
        args: list[str] = [
            "put",
            "--uri",
            uri,
            "--kind",
            kind,
            f"--title={title}",
            "--author",
            author,
            "--body",
            "-",
        ]
        for scope in write_scopes:
            args.extend(["--write-scope", scope])
        for tag in tags:
            args.append(f"--tag={tag}")
        if trace_id:
            args.extend(["--trace", trace_id])
        if envelope_id:
            args.extend(["--envelope", envelope_id])
        for src in source_uris:
            args.extend(["--source-uri", src])
        if create_only:
            args.append("--create-only")

        data = self._invoke_json(args, stdin_text=body)
        cc = data.get("claim_check")
        if not isinstance(cc, dict) or not cc.get("uri") or not cc.get("sha256"):
            raise HarnessError("agent-memory put response missing 'claim_check'.")
        red_raw = data.get("redactions_applied", 0)
        red_count = int(red_raw) if isinstance(red_raw, int) and not isinstance(red_raw, bool) else 0
        saved_uri = _as_str(cc["uri"])
        saved_sha = _as_str(cc["sha256"])
        return MemoryPutReceipt(
            uri=saved_uri,
            sha256=saved_sha,
            claim_check=_as_str(cc.get("claim_check"), default=f"{saved_uri}#sha256={saved_sha}"),
            created=bool(data.get("created", True)),
            redactions_applied=red_count,
        )

    def get(
        self,
        uri: str,
        *,
        read_scopes: tuple[str, ...],
        expected_sha256: str | None = None,
    ) -> MemoryDocument:
        args: list[str] = ["get"]
        for scope in read_scopes:
            args.extend(["--read-scope", scope])
        if expected_sha256:
            args.extend(["--sha256", expected_sha256])
        args.extend(["--", uri])

        data = self._invoke_json(args)
        meta = data.get("meta")
        if not isinstance(meta, dict):
            raise HarnessError("agent-memory get response missing 'meta'.")
        return MemoryDocument(
            uri=_as_str(meta.get("uri"), default=uri),
            sha256=_as_str(meta.get("sha256")),
            kind=_as_str(meta.get("kind"), default="note"),
            title=_as_str(meta.get("title")),
            body=_as_str(data.get("body")),
            tags=_as_tags(meta.get("tags")),
            author=_as_str(meta.get("author")),
        )

    def record_inject(
        self,
        *,
        uris: Sequence[str],
        actor: str,
        read_scopes: tuple[str, ...],
        trace_id: str = "",
    ) -> int:
        uri_list = [u for u in uris if u]
        if not uri_list:
            return 0
        args: list[str] = ["record-inject", "--actor", actor]
        if trace_id:
            args.extend(["--trace", trace_id])
        for scope in read_scopes:
            args.extend(["--read-scope", scope])
        for uri in uri_list:
            args.extend(["--uri", uri])
        data = self._invoke_json(args)
        raw = data.get("recorded", data.get("count", len(uri_list)))
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else len(uri_list)
