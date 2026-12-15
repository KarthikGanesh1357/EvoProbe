"""Persistence tests for the SQLite agent session store."""

from __future__ import annotations

from pathlib import Path

import pytest

from evoprobe.agent.sessions import (
    AgentSessionNotFound,
    AgentSessionStore,
    AgentToolCallRecord,
)


def _store(tmp_path: Path) -> AgentSessionStore:
    return AgentSessionStore(tmp_path / "agent.sqlite3")


def test_create_and_get_session(tmp_path: Path) -> None:
    store = _store(tmp_path)
    session = store.create_session("LTEE exploration")
    loaded = store.get_session(session.session_id)
    assert loaded.title == "LTEE exploration"
    assert loaded.messages == ()


def test_first_user_message_titles_the_session(tmp_path: Path) -> None:
    store = _store(tmp_path)
    session = store.create_session()
    store.append_message(session.session_id, "user", "Compare mechanisms\nsecond line")
    assert store.get_session(session.session_id).title == "Compare mechanisms"


def test_explicit_title_is_kept(tmp_path: Path) -> None:
    store = _store(tmp_path)
    session = store.create_session("Custom title")
    store.append_message(session.session_id, "user", "hello")
    assert store.get_session(session.session_id).title == "Custom title"


def test_set_title(tmp_path: Path) -> None:
    store = _store(tmp_path)
    session = store.create_session()
    store.set_title(session.session_id, "Generated title")
    assert store.get_session(session.session_id).title == "Generated title"
    with pytest.raises(AgentSessionNotFound):
        store.set_title("agt_missing", "x")
    with pytest.raises(ValueError):
        store.set_title(session.session_id, "   ")


def test_delete_session(tmp_path: Path) -> None:
    store = _store(tmp_path)
    session = store.create_session()
    store.append_message(session.session_id, "user", "x")
    store.delete_session(session.session_id)
    with pytest.raises(AgentSessionNotFound):
        store.get_session(session.session_id)
    with pytest.raises(AgentSessionNotFound):
        store.delete_session(session.session_id)


def test_default_title(tmp_path: Path) -> None:
    assert _store(tmp_path).create_session().title == "New research session"


def test_append_message_with_tool_calls(tmp_path: Path) -> None:
    store = _store(tmp_path)
    session = store.create_session()
    record = AgentToolCallRecord(
        call_id="call_1", name="list_datasets", arguments="{}", result="[]", ok=True
    )
    store.append_message(session.session_id, "user", "hello")
    store.append_message(session.session_id, "assistant", "hi", (record,))
    messages = store.get_session(session.session_id).messages
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].tool_calls == (record,)


def test_messages_persist_across_store_instances(tmp_path: Path) -> None:
    session = _store(tmp_path).create_session()
    _store(tmp_path).append_message(session.session_id, "user", "survives")
    assert _store(tmp_path).get_session(session.session_id).messages[0].content == "survives"


def test_sessions_listed_most_recent_first(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = store.create_session("first")
    second = store.create_session("second")
    store.append_message(first.session_id, "user", "touch")
    assert [session.session_id for session in store.list_sessions()] == [
        first.session_id,
        second.session_id,
    ]


def test_unknown_session_raises(tmp_path: Path) -> None:
    with pytest.raises(AgentSessionNotFound):
        _store(tmp_path).get_session("agt_missing")
    with pytest.raises(AgentSessionNotFound):
        _store(tmp_path).append_message("agt_missing", "user", "x")
