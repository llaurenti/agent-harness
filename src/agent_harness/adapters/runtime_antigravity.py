"""Connect HTTP+JSON runtime adapter for Antigravity ConversationService."""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from agent_harness.domain import RuntimeAdapterError, RuntimeHandle, RuntimeState

_SERVICE_PREFIX = "product.v1.ConversationService"
_SANDBOX_HINT = "server unreachable or blocked by sandbox; retry outside sandbox if needed"
_HOSTNAME_RE = re.compile(
    r"\A[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*\Z"
)
_IPV6_ADDR_RE = re.compile(r"\A\[([^\]]+)\]:([0-9]{1,5})\Z")
_FORBIDDEN_ADDR_CHARS = frozenset("/?#@")
_MAX_ERR_READ_BYTES = 65536
_BASE_ERR_READ_BYTES = 8192
_MAX_ERR_PREVIEW_CHARS = 300


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses all 3xx redirects so CSRF tokens are never forwarded elsewhere."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        del msg, newurl
        raise urllib.error.HTTPError(
            req.full_url, code, "Redirects are disallowed", headers, fp
        )

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        del msg
        raise urllib.error.HTTPError(
            req.full_url, code, "Redirects are disallowed", headers, fp
        )

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _has_control_char(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


class AntigravityRuntimeAdapter:
    """Implements RuntimePort via Antigravity's local Connect HTTP+JSON service."""

    name = "antigravity"

    def __init__(
        self,
        *,
        address: str | None = None,
        csrf_token: str | None = None,
        project_id: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._raw_address = (
            os.environ.get("ANTIGRAVITY_LS_ADDRESS", "") if address is None else address
        )
        self._csrf_token = (
            os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "")
            if csrf_token is None
            else csrf_token
        )
        raw_project = (
            os.environ.get("ANTIGRAVITY_PROJECT_ID", "")
            if project_id is None
            else project_id
        )
        self._project_id = raw_project.strip()
        self._timeout_seconds = timeout_seconds
        # Bypass HTTP(S) proxies and refuse redirects so CSRF credentials stay strictly local.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def __repr__(self) -> str:
        token_state = "<set>" if self._csrf_token else "<unset>"
        return (
            f"AntigravityRuntimeAdapter(address={self._scrub_token(self._raw_address)!r}, "
            f"csrf_token={token_state}, project_id={self._project_id!r})"
        )

    def _scrub_token(self, text: str) -> str:
        if not self._csrf_token:
            return text
        masked = text.replace(self._csrf_token, "[REDACTED:CSRF_TOKEN]")
        quoted = urllib.parse.quote(self._csrf_token, safe="")
        if quoted and quoted != self._csrf_token:
            masked = masked.replace(quoted, "[REDACTED:CSRF_TOKEN]")
        return masked

    def _validated_address(self, method: str) -> str:
        raw = self._raw_address
        if not raw:
            raise RuntimeAdapterError(
                "ANTIGRAVITY_LS_ADDRESS is not set; cannot call "
                f"ConversationService.{method}."
            )
        if _has_control_char(raw) or any(ch.isspace() for ch in raw):
            raise RuntimeAdapterError(
                "Invalid ANTIGRAVITY_LS_ADDRESS: contains whitespace or control characters."
            )
        addr = raw[len("http://"):] if raw.startswith("http://") else raw
        if not addr or "://" in addr or any(ch in _FORBIDDEN_ADDR_CHARS for ch in addr):
            raise RuntimeAdapterError(
                f"Invalid ANTIGRAVITY_LS_ADDRESS (expected host:port): "
                f"{self._scrub_token(addr)!r}."
            )

        if addr.startswith("["):
            match = _IPV6_ADDR_RE.fullmatch(addr)
            if not match:
                raise RuntimeAdapterError(
                    f"Invalid ANTIGRAVITY_LS_ADDRESS IPv6 format (expected [host]:port): "
                    f"{self._scrub_token(addr)!r}."
                )
            host_str, port_str = match.group(1), match.group(2)
            try:
                ipaddress.IPv6Address(host_str)
            except ValueError:
                raise RuntimeAdapterError(
                    f"Invalid ANTIGRAVITY_LS_ADDRESS IPv6 host: {self._scrub_token(addr)!r}."
                ) from None
            port = int(port_str)
            if not (1 <= port <= 65535):
                raise RuntimeAdapterError(
                    f"Invalid ANTIGRAVITY_LS_ADDRESS port: {port}."
                )
            return addr

        if addr.count(":") != 1:
            raise RuntimeAdapterError(
                f"Invalid ANTIGRAVITY_LS_ADDRESS (expected host:port): "
                f"{self._scrub_token(addr)!r}."
            )
        host_str, port_str = addr.split(":", 1)
        if not _HOSTNAME_RE.fullmatch(host_str):
            raise RuntimeAdapterError(
                f"Invalid ANTIGRAVITY_LS_ADDRESS host: {self._scrub_token(addr)!r}."
            )
        if not (port_str.isascii() and port_str.isdigit()):
            raise RuntimeAdapterError(
                f"Invalid ANTIGRAVITY_LS_ADDRESS port in {self._scrub_token(addr)!r}."
            )
        port = int(port_str)
        if not (1 <= port <= 65535):
            raise RuntimeAdapterError(
                f"Invalid ANTIGRAVITY_LS_ADDRESS port: {port}."
            )
        return addr

    def _validated_csrf_token(self, method: str) -> str:
        token = self._csrf_token
        if not token:
            raise RuntimeAdapterError(
                "ANTIGRAVITY_CSRF_TOKEN is not set; cannot authenticate with "
                f"ConversationService.{method}."
            )
        if "\r" in token or "\n" in token or "\x00" in token:
            raise RuntimeAdapterError(
                "ANTIGRAVITY_CSRF_TOKEN contains forbidden control characters (CR/LF/NUL)."
            )
        return token

    def _read_scrubbed_error_body(self, exc: urllib.error.HTTPError) -> str:
        read_limit = min(
            _MAX_ERR_READ_BYTES,
            max(_BASE_ERR_READ_BYTES, len(self._csrf_token) * 4 + 4096),
        )
        try:
            raw_bytes = exc.read(read_limit)
        except (OSError, http.client.HTTPException):
            return ""
        finally:
            try:
                exc.close()
            except OSError:
                pass
        if not raw_bytes:
            return ""
        decoded = raw_bytes.decode("utf-8", errors="replace")
        # If the read hit read_limit, drop a token-length tail so a token split across the
        # byte read boundary cannot survive scrubbing.
        if len(raw_bytes) == read_limit and len(self._csrf_token) > 1:
            decoded = decoded[: -(len(self._csrf_token) - 1)]
        # Scrub FIRST, then truncate, so a token spanning offset 300 cannot partially leak.
        scrubbed_full = self._scrub_token(decoded.strip())
        return scrubbed_full[:_MAX_ERR_PREVIEW_CHARS]

    def _post(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        addr = self._validated_address(method)
        csrf_token = self._validated_csrf_token(method)

        url = f"http://{addr}/{_SERVICE_PREFIX}/{method}"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf_token,
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")

        try:
            with self._opener.open(req, timeout=self._timeout_seconds) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            safe_body = self._read_scrubbed_error_body(exc)
            suffix = f": {safe_body}" if safe_body else ""
            if 300 <= exc.code < 400:
                raise RuntimeAdapterError(
                    f"ConversationService.{method} returned HTTP {exc.code} "
                    f"(redirects are disallowed to protect credentials){suffix}"
                ) from None
            if exc.code == 403:
                raise RuntimeAdapterError(
                    f"ConversationService.{method} returned HTTP 403 "
                    f"({_SANDBOX_HINT}){suffix}"
                ) from None
            raise RuntimeAdapterError(
                f"ConversationService.{method} returned HTTP {exc.code}{suffix}"
            ) from None
        except urllib.error.URLError as exc:
            reason = self._scrub_token(str(exc.reason))
            raise RuntimeAdapterError(
                f"ConversationService.{method} failed ({_SANDBOX_HINT}): {reason}"
            ) from None
        except http.client.HTTPException as exc:
            detail = self._scrub_token(str(exc))
            raise RuntimeAdapterError(
                f"ConversationService.{method} HTTP protocol error "
                f"({type(exc).__name__}): {detail}"
            ) from None
        except (TimeoutError, OSError, ValueError) as exc:
            detail = self._scrub_token(str(exc))
            raise RuntimeAdapterError(
                f"ConversationService.{method} connection error ({_SANDBOX_HINT}): {detail}"
            ) from None

        try:
            parsed = json.loads(raw_resp)
        except json.JSONDecodeError as exc:
            raise RuntimeAdapterError(
                f"ConversationService.{method} returned invalid JSON: "
                f"{self._scrub_token(exc.msg)}"
            ) from None

        if not isinstance(parsed, dict):
            raise RuntimeAdapterError(
                f"ConversationService.{method} returned unexpected JSON type "
                f"({type(parsed).__name__}); expected object."
            )
        return parsed

    def create_session(
        self,
        *,
        title: str,
        prompt: str,
        model: str | None,
        tags: tuple[str, ...],
        pin: bool,
    ) -> RuntimeHandle:
        payload: dict[str, Any] = {}
        if self._project_id:
            payload["projectId"] = self._project_id
        if title:
            payload["title"] = title
        if model:
            payload["model"] = model
        if tags:
            payload["tags"] = list(tags)
        if prompt:
            payload["prompt"] = [{"text": prompt}]

        data = self._post("CreateConversation", payload)
        conv_obj = data.get("conversation")
        conv_id: str | None = None
        if isinstance(conv_obj, dict) and isinstance(conv_obj.get("id"), str):
            conv_id = conv_obj["id"].strip() or None
        elif isinstance(data.get("id"), str):
            conv_id = data["id"].strip() or None

        if not conv_id:
            keys = (
                ", ".join(sorted(self._scrub_token(str(k)) for k in data.keys()))
                or "empty"
            )
            raise RuntimeAdapterError(
                "ConversationService.CreateConversation response had unexpected shape "
                f"(missing conversation.id; top-level keys: {keys})."
            )

        safe_conv_id = self._scrub_token(conv_id)
        warnings: list[str] = []
        if pin:
            annotations: dict[str, Any] = {"pinned": True}
            if title:
                annotations["title"] = title
            try:
                self._post(
                    "UpdateConversation",
                    {
                        "conversationId": conv_id,
                        "annotations": annotations,
                    },
                )
            except RuntimeAdapterError as exc:
                warnings.append(
                    self._scrub_token(
                        f"Conversation {safe_conv_id} created, but pinning via "
                        f"UpdateConversation failed: {exc}"
                    )
                )

        return RuntimeHandle(
            conversation_id=safe_conv_id,
            runtime=self.name,
            title=self._scrub_token(title),
            warnings=tuple(warnings),
        )

    def get_state(self, conversation_id: str) -> RuntimeState:
        data = self._post("GetConversation", {"conversationId": conversation_id})
        conv = data.get("conversation") if isinstance(data.get("conversation"), dict) else data
        if not isinstance(conv, dict):
            raise RuntimeAdapterError(
                "ConversationService.GetConversation returned unexpected response shape."
            )
        state_obj = conv.get("state") if isinstance(conv.get("state"), dict) else {}
        ann_obj = conv.get("annotations") if isinstance(conv.get("annotations"), dict) else {}

        run_state = state_obj.get("runState")
        status = str(run_state) if isinstance(run_state, str) and run_state else "UNKNOWN"
        summary_raw = state_obj.get("summary")
        summary = self._scrub_token(str(summary_raw)) if isinstance(summary_raw, str) else ""
        updated_raw = state_obj.get("updateTime")
        updated_at = (
            self._scrub_token(str(updated_raw)) if isinstance(updated_raw, str) else None
        )

        return RuntimeState(
            status=self._scrub_token(status),
            summary=summary,
            archived=bool(ann_obj.get("archived", False)),
            pinned=bool(ann_obj.get("pinned", False)),
            updated_at=updated_at,
        )

    def archive_session(self, conversation_id: str) -> None:
        self._post(
            "UpdateConversation",
            {
                "conversationId": conversation_id,
                "annotations": {"archived": True},
            },
        )
