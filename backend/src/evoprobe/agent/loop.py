"""Bounded tool-calling loop for the EvoProbe research agent."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from evoprobe.agent.providers import ChatModel
from evoprobe.agent.sessions import AgentToolCallRecord
from evoprobe.agent.tools import TOOL_SPECS, dispatch_tool

SYSTEM_PROMPT = (
    "You are the EvoProbe research assistant. Use the provided tools for every "
    "scientific number, dataset fact, posterior probability, information-gain value, or "
    "warning; never invent, estimate, or recall them from memory. Cite the dataset id "
    "and its provenance in answers. Posterior probabilities are research outputs, not "
    "biological conclusions: state uncertainty and limitations, and surface the "
    "warnings returned by tools. Be concise."
)

MAX_STEPS = 6
MAX_TOOL_RESULT_CHARS = 6000
MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_CHARS = 4000


@dataclass(frozen=True, slots=True)
class AgentToken:
    text: str


@dataclass(frozen=True, slots=True)
class AgentToolCall:
    record: AgentToolCallRecord


@dataclass(frozen=True, slots=True)
class AgentDone:
    content: str
    tool_calls: tuple[AgentToolCallRecord, ...]


AgentEvent = AgentToken | AgentToolCall | AgentDone


def run_agent(
    model: ChatModel,
    messages: list[dict[str, object]],
    *,
    max_steps: int = MAX_STEPS,
    dispatch: Callable[[str, Mapping[str, object]], object] = dispatch_tool,
) -> Iterator[AgentEvent]:
    """Stream one assistant turn, executing tool calls until the model answers.

    ``messages`` is mutated with the assistant and tool messages of the turn; callers
    persist only the final text and tool trace.
    """
    executed: list[AgentToolCallRecord] = []
    for _ in range(max_steps):
        content = ""
        pending: dict[int, dict[str, str]] = {}
        for delta in model.stream(messages, TOOL_SPECS):
            if delta.content:
                content += delta.content
                yield AgentToken(delta.content)
            for fragment in delta.tool_calls:
                entry = pending.setdefault(
                    fragment.index, {"id": "", "name": "", "arguments": ""}
                )
                if fragment.call_id:
                    entry["id"] = fragment.call_id
                if fragment.name:
                    entry["name"] = fragment.name
                entry["arguments"] += fragment.arguments
        if not pending:
            yield AgentDone(content, tuple(executed))
            return
        calls = [
            (entry["id"] or f"call_{index}", entry["name"], entry["arguments"] or "{}")
            for index, entry in sorted(pending.items())
        ]
        messages.append(
            {
                "role": "assistant",
                "content": content or None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                    for call_id, name, arguments in calls
                ],
            }
        )
        for call_id, name, raw_arguments in calls:
            try:
                arguments = json.loads(raw_arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("tool arguments must be a JSON object")
                result: object = dispatch(name, arguments)
                ok = True
            except Exception as exc:  # noqa: BLE001 - the model must see any tool failure
                result = {"error": str(exc)}
                ok = False
            serialized = json.dumps(result, default=str)
            if len(serialized) > MAX_TOOL_RESULT_CHARS:
                serialized = (
                    serialized[:MAX_TOOL_RESULT_CHARS]
                    + "... [truncated: request narrower arguments for full output]"
                )
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": serialized}
            )
            record = AgentToolCallRecord(
                call_id=call_id,
                name=name,
                arguments=raw_arguments,
                result=serialized,
                ok=ok,
            )
            executed.append(record)
            yield AgentToolCall(record)
    yield AgentDone(
        "Tool-call limit reached before a final answer. Review the tool results above.",
        tuple(executed),
    )


def conversation_messages(
    history: Sequence[tuple[str, str]],
    user_content: str,
    *,
    max_history_messages: int = MAX_HISTORY_MESSAGES,
    max_message_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, object]]:
    """Build provider messages from a bounded window of stored history."""
    messages: list[dict[str, object]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(
        {"role": role, "content": content[:max_message_chars]}
        for role, content in history[-max_history_messages:]
    )
    messages.append({"role": "user", "content": user_content})
    return messages
