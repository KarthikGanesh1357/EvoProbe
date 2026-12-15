"""Chat-model providers for the research agent.

The agent loop speaks only :class:`ChatDelta`. The OpenAI-compatible provider streams
from Groq (or any compatible endpoint); the scripted provider makes the loop fully
testable without a network or an API key.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx


class AgentProviderError(RuntimeError):
    """The chat provider failed or returned an invalid stream."""


@dataclass(frozen=True, slots=True)
class ToolCallDelta:
    """A fragment of one streamed tool call."""

    index: int
    call_id: str | None = None
    name: str | None = None
    arguments: str = ""


@dataclass(frozen=True, slots=True)
class ChatDelta:
    """One streamed chunk of an assistant turn."""

    content: str = ""
    tool_calls: tuple[ToolCallDelta, ...] = ()
    finish_reason: str | None = None


class ChatModel(Protocol):
    """A streaming chat model with optional tool calling."""

    def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
    ) -> Iterator[ChatDelta]: ...


@dataclass(frozen=True, slots=True)
class OpenAIChatModel:
    """Streaming client for an OpenAI-compatible ``/chat/completions`` endpoint."""

    api_key: str
    model: str
    base_url: str = "https://api.groq.com/openai/v1"
    timeout_seconds: float = 60.0
    temperature: float = 0.2

    def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
    ) -> Iterator[ChatDelta]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            client = httpx.Client(timeout=self.timeout_seconds)
            with client, client.stream(
                "POST",
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")
                    raise AgentProviderError(
                        f"chat provider returned {response.status_code}: {body[:500]}"
                    )
                yield from _parse_stream(response.iter_lines())
        except httpx.HTTPError as exc:
            raise AgentProviderError(f"chat provider request failed: {exc}") from exc


def _parse_stream(lines: Iterator[str]) -> Iterator[ChatDelta]:
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            return
        try:
            parsed = json.loads(payload)
            choice = parsed["choices"][0]
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            raise AgentProviderError(f"invalid streamed chunk: {payload[:200]}") from exc
        delta = choice.get("delta") or {}
        tool_calls = tuple(
            ToolCallDelta(
                index=int(call.get("index", 0)),
                call_id=call.get("id"),
                name=(call.get("function") or {}).get("name"),
                arguments=(call.get("function") or {}).get("arguments") or "",
            )
            for call in delta.get("tool_calls") or ()
        )
        yield ChatDelta(
            content=delta.get("content") or "",
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
        )


@dataclass(slots=True)
class ScriptedChatModel:
    """Deterministic provider that replays prepared turns (tests and offline demo)."""

    turns: list[tuple[ChatDelta, ...]] = field(default_factory=list)
    calls: list[list[Mapping[str, object]]] = field(default_factory=list)

    def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
    ) -> Iterator[ChatDelta]:
        self.calls.append(list(messages))
        if not self.turns:
            raise AgentProviderError("scripted model has no turns left")
        yield from self.turns.pop(0)
