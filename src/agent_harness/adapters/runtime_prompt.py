"""Offline/stdout runtime adapter for piping prompts to any LLM CLI."""

from __future__ import annotations

from agent_harness.domain import RuntimeHandle, RuntimeState


class PromptRuntimeAdapter:
    """Implements RuntimePort without external network dependencies."""

    name = "prompt"

    def create_session(
        self,
        *,
        title: str,
        prompt: str,
        model: str | None,
        tags: tuple[str, ...],
        pin: bool,
    ) -> RuntimeHandle:
        del model, tags, pin
        return RuntimeHandle(
            conversation_id=None,
            runtime=self.name,
            title=title,
            output=prompt,
        )

    def get_state(self, conversation_id: str) -> RuntimeState:
        del conversation_id
        return RuntimeState(status="LOCAL_PROMPT")

    def archive_session(self, conversation_id: str) -> None:
        del conversation_id
