"""Tests for the bounded tool-calling agent loop."""

from __future__ import annotations

import json

from evoprobe.agent.loop import (
    AgentDone,
    AgentToken,
    AgentToolCall,
    conversation_messages,
    run_agent,
)
from evoprobe.agent.providers import ChatDelta, ScriptedChatModel, ToolCallDelta


def _tool_turn(name: str, arguments: str = "{}") -> tuple[ChatDelta, ...]:
    return (
        ChatDelta(
            tool_calls=(
                ToolCallDelta(index=0, call_id="call_1", name=name, arguments=arguments),
            ),
            finish_reason="tool_calls",
        ),
    )


def _answer_turn(text: str) -> tuple[ChatDelta, ...]:
    return tuple(
        ChatDelta(content=word if index == 0 else f" {word}")
        for index, word in enumerate(text.split(" "))
    )


def test_runs_tool_then_streams_answer() -> None:
    model = ScriptedChatModel(turns=[_tool_turn("list_datasets"), _answer_turn("two datasets")])
    messages: list[dict[str, object]] = [{"role": "user", "content": "what data?"}]
    events = list(run_agent(model, messages))
    tokens = [event.text for event in events if isinstance(event, AgentToken)]
    calls = [event.record for event in events if isinstance(event, AgentToolCall)]
    done = [event for event in events if isinstance(event, AgentDone)]
    assert "".join(tokens) == "two datasets"
    assert len(calls) == 1 and calls[0].name == "list_datasets" and calls[0].ok
    assert done[-1].content == "two datasets"
    assert any(message["role"] == "tool" for message in messages)
    tool_message = next(message for message in messages if message["role"] == "tool")
    assert json.loads(str(tool_message["content"]))


def test_tool_failure_is_reported_to_model() -> None:
    model = ScriptedChatModel(turns=[_tool_turn("no_such_tool"), _answer_turn("failed")])
    messages: list[dict[str, object]] = [{"role": "user", "content": "x"}]
    events = list(run_agent(model, messages))
    call = next(event for event in events if isinstance(event, AgentToolCall))
    assert call.record.ok is False
    assert "unknown tool" in call.record.result


def test_invalid_arguments_are_reported() -> None:
    model = ScriptedChatModel(
        turns=[_tool_turn("get_dataset", "not json"), _answer_turn("failed")]
    )
    events = list(run_agent(model, [{"role": "user", "content": "x"}]))
    call = next(event for event in events if isinstance(event, AgentToolCall))
    assert call.record.ok is False


def test_large_tool_results_are_truncated_for_the_model() -> None:
    model = ScriptedChatModel(
        turns=[_tool_turn("get_dataset", '{"dataset_id": "x"}'), _answer_turn("done")]
    )
    messages: list[dict[str, object]] = [{"role": "user", "content": "x"}]
    huge = {"blob": "a" * 20000}
    events = list(run_agent(model, messages, dispatch=lambda name, args: huge))
    call = next(event for event in events if isinstance(event, AgentToolCall))
    assert len(call.record.result) < 20000
    assert "truncated" in call.record.result


def test_step_limit_is_enforced() -> None:
    model = ScriptedChatModel(turns=[_tool_turn("list_datasets") for _ in range(3)])
    events = list(
        run_agent(model, [{"role": "user", "content": "loop"}], max_steps=2)
    )
    done = [event for event in events if isinstance(event, AgentDone)][-1]
    assert "limit" in done.content.lower()


def test_conversation_messages_include_system_history_and_turn() -> None:
    messages = conversation_messages([("user", "earlier"), ("assistant", "reply")], "now")
    assert messages[0]["role"] == "system"
    assert [message["role"] for message in messages[1:]] == [
        "user",
        "assistant",
        "user",
    ]
    assert messages[-1]["content"] == "now"


def test_conversation_messages_window_history() -> None:
    history = [("user", f"message {index}") for index in range(15)]
    messages = conversation_messages(history, "now")
    assert len(messages) == 1 + 10 + 1
    assert messages[1]["content"] == "message 5"
    assert messages[-1]["content"] == "now"


def test_conversation_messages_truncate_long_content() -> None:
    messages = conversation_messages([("assistant", "x" * 10000)], "now")
    assert len(str(messages[1]["content"])) == 4000
