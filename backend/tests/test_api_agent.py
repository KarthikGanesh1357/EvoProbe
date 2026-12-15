"""SSE streaming and persistence tests for the agent chat endpoints."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evoprobe.agent.providers import ChatDelta, ScriptedChatModel, ToolCallDelta
from evoprobe.agent.sessions import AgentSessionStore
from evoprobe.api.main import AgentRuntime, app, get_agent_runtime, get_agent_store

client = TestClient(app)


def _tool_turn() -> tuple[ChatDelta, ...]:
    return (
        ChatDelta(
            tool_calls=(
                ToolCallDelta(index=0, call_id="call_1", name="list_datasets", arguments="{}"),
            ),
            finish_reason="tool_calls",
        ),
    )


def _answer_turn() -> tuple[ChatDelta, ...]:
    return (ChatDelta(content="Here are the "), ChatDelta(content="datasets."))


@pytest.fixture()
def agent_env(tmp_path: Path) -> Iterator[tuple[AgentSessionStore, ScriptedChatModel]]:
    store = AgentSessionStore(tmp_path / "agent.sqlite3")
    model = ScriptedChatModel(
        turns=[(ChatDelta(content="Dataset overview"),), _tool_turn(), _answer_turn()]
    )
    app.dependency_overrides[get_agent_store] = lambda: store
    app.dependency_overrides[get_agent_runtime] = lambda: AgentRuntime(
        model=model, max_steps=4
    )
    yield store, model
    app.dependency_overrides.clear()


def test_send_message_streams_and_persists(
    agent_env: tuple[AgentSessionStore, ScriptedChatModel],
) -> None:
    store, _ = agent_env
    session = client.post("/api/v1/agent/sessions", json={"title": "test"}).json()
    with client.stream(
        "POST",
        f"/api/v1/agent/sessions/{session['session_id']}/messages",
        json={"content": "What datasets exist?"},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    assert '"event": "token"' in body
    assert '"event": "tool_call"' in body
    messages = store.get_session(session["session_id"]).messages
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].content == "Here are the datasets."
    assert messages[1].tool_calls[0].name == "list_datasets"
    assert store.get_session(session["session_id"]).title == "Dataset overview"


def test_delete_session(
    agent_env: tuple[AgentSessionStore, ScriptedChatModel],
) -> None:
    session = client.post("/api/v1/agent/sessions", json={}).json()
    assert client.delete(f"/api/v1/agent/sessions/{session['session_id']}").status_code == 204
    assert client.get(f"/api/v1/agent/sessions/{session['session_id']}").status_code == 404
    assert client.delete("/api/v1/agent/sessions/agt_missing").status_code == 404


def test_session_detail_returns_history(
    agent_env: tuple[AgentSessionStore, ScriptedChatModel],
) -> None:
    store, _ = agent_env
    session = client.post("/api/v1/agent/sessions", json={}).json()
    store.append_message(session["session_id"], "user", "hello")
    detail = client.get(f"/api/v1/agent/sessions/{session['session_id']}").json()
    assert detail["message_count"] == 1
    assert detail["messages"][0]["content"] == "hello"


def test_unknown_session_is_404(
    agent_env: tuple[AgentSessionStore, ScriptedChatModel],
) -> None:
    assert client.get("/api/v1/agent/sessions/agt_missing").status_code == 404


def test_sessions_listing(
    agent_env: tuple[AgentSessionStore, ScriptedChatModel],
) -> None:
    client.post("/api/v1/agent/sessions", json={"title": "one"})
    client.post("/api/v1/agent/sessions", json={"title": "two"})
    titles = {entry["title"] for entry in client.get("/api/v1/agent/sessions").json()}
    assert titles == {"one", "two"}
