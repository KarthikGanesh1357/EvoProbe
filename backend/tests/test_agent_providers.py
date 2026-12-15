"""Tests for streamed chat-provider parsing."""

from __future__ import annotations

import pytest

from evoprobe.agent.providers import (
    AgentProviderError,
    ChatDelta,
    ScriptedChatModel,
    _parse_stream,
)


def _chunk(delta: dict[str, object], finish: str | None = None) -> str:
    import json

    return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]})


def test_parses_content_chunks() -> None:
    lines = [_chunk({"content": "hello "}), _chunk({"content": "world"}), "data: [DONE]"]
    deltas = list(_parse_stream(iter(lines)))
    assert "".join(delta.content for delta in deltas) == "hello world"


def test_parses_tool_call_fragments() -> None:
    lines = [
        _chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "list_datasets", "arguments": ""},
                    }
                ]
            }
        ),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
    ]
    deltas = list(_parse_stream(iter(lines)))
    fragments = [fragment for delta in deltas for fragment in delta.tool_calls]
    assert fragments[0].call_id == "call_1"
    assert fragments[0].name == "list_datasets"
    assert "".join(fragment.arguments for fragment in fragments) == "{}"


def test_ignores_non_data_lines() -> None:
    assert list(_parse_stream(iter(["", ": keep-alive", "data: [DONE]"]))) == []


def test_rejects_invalid_chunk() -> None:
    with pytest.raises(AgentProviderError):
        list(_parse_stream(iter(["data: not-json"])))


def test_scripted_model_replays_turns() -> None:
    model = ScriptedChatModel(turns=[(ChatDelta(content="a"),), (ChatDelta(content="b"),)])
    assert [delta.content for delta in model.stream([], [])] == ["a"]
    assert [delta.content for delta in model.stream([], [])] == ["b"]
    with pytest.raises(AgentProviderError):
        list(model.stream([], []))
