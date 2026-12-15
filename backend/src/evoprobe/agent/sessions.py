"""SQLite-backed persistence for agent chat sessions."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class AgentSessionNotFound(KeyError):
    """The requested chat session does not exist."""


@dataclass(frozen=True, slots=True)
class AgentToolCallRecord:
    call_id: str
    name: str
    arguments: str
    result: str
    ok: bool


@dataclass(frozen=True, slots=True)
class AgentMessage:
    message_id: str
    role: str
    content: str
    tool_calls: tuple[AgentToolCallRecord, ...]
    created_at: str


@dataclass(frozen=True, slots=True)
class AgentSession:
    session_id: str
    title: str
    created_at: str
    updated_at: str
    messages: tuple[AgentMessage, ...] = ()


def default_agent_db_path() -> Path:
    """Return ``.evoprobe/agent.sqlite3`` at the repository root unless overridden."""
    configured = os.environ.get("EVOPROBE_AGENT_DB")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[4] / ".evoprobe" / "agent.sqlite3"


def _now() -> str:
    return datetime.now(UTC).isoformat()


DEFAULT_SESSION_TITLE = "New research session"


def _title_from_content(content: str) -> str:
    first_line = next((line.strip() for line in content.splitlines() if line.strip()), "")
    return first_line[:60] or DEFAULT_SESSION_TITLE


class AgentSessionStore:
    """Small SQLite store; one connection per operation keeps it thread-safe."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = (path or default_agent_db_path()).resolve()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._backfill_titles(connection)

    @staticmethod
    def _backfill_titles(connection: sqlite3.Connection) -> None:
        """Derive titles for sessions created before automatic titling existed."""
        untitled = connection.execute(
            "SELECT session_id FROM sessions WHERE title = ?", (DEFAULT_SESSION_TITLE,)
        ).fetchall()
        for (session_id,) in untitled:
            first = connection.execute(
                "SELECT content FROM messages WHERE session_id = ? AND role = 'user' "
                "ORDER BY created_at, rowid LIMIT 1",
                (session_id,),
            ).fetchone()
            if first is not None:
                connection.execute(
                    "UPDATE sessions SET title = ? WHERE session_id = ?",
                    (_title_from_content(first[0]), session_id),
                )

    @property
    def path(self) -> Path:
        return self._path

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def create_session(self, title: str | None = None) -> AgentSession:
        session_id = f"agt_{uuid4().hex}"
        timestamp = _now()
        resolved_title = (title or DEFAULT_SESSION_TITLE).strip() or DEFAULT_SESSION_TITLE
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?)",
                (session_id, resolved_title, timestamp, timestamp),
            )
        return AgentSession(session_id, resolved_title, timestamp, timestamp)

    def list_sessions(self) -> tuple[AgentSession, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions "
                "ORDER BY updated_at DESC"
            ).fetchall()
        return tuple(AgentSession(*row) for row in rows)

    def get_session(self, session_id: str) -> AgentSession:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions "
                "WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise AgentSessionNotFound(f"unknown agent session: {session_id}")
            message_rows = connection.execute(
                "SELECT message_id, role, content, tool_calls, created_at FROM messages "
                "WHERE session_id = ? ORDER BY created_at, rowid",
                (session_id,),
            ).fetchall()
        messages = tuple(
            AgentMessage(
                message_id=message_id,
                role=role,
                content=content,
                tool_calls=tuple(
                    AgentToolCallRecord(**entry) for entry in json.loads(tool_calls)
                ),
                created_at=created_at,
            )
            for message_id, role, content, tool_calls, created_at in message_rows
        )
        return AgentSession(
            session_id=row[0],
            title=row[1],
            created_at=row[2],
            updated_at=row[3],
            messages=messages,
        )

    def set_title(self, session_id: str, title: str) -> None:
        """Replace a session's title; used once a model-generated title is available."""
        resolved = title.strip()
        if not resolved:
            raise ValueError("title must not be empty")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE sessions SET title = ? WHERE session_id = ?",
                (resolved[:200], session_id),
            )
            if cursor.rowcount == 0:
                raise AgentSessionNotFound(f"unknown agent session: {session_id}")

    def delete_session(self, session_id: str) -> None:
        """Delete a session and all of its messages."""
        with self._connect() as connection:
            connection.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor = connection.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            if cursor.rowcount == 0:
                raise AgentSessionNotFound(f"unknown agent session: {session_id}")

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: tuple[AgentToolCallRecord, ...] = (),
    ) -> AgentMessage:
        message = AgentMessage(
            message_id=f"msg_{uuid4().hex}",
            role=role,
            content=content,
            tool_calls=tool_calls,
            created_at=_now(),
        )
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if exists is None:
                raise AgentSessionNotFound(f"unknown agent session: {session_id}")
            connection.execute(
                "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                (
                    message.message_id,
                    session_id,
                    role,
                    content,
                    json.dumps([asdict(entry) for entry in tool_calls]),
                    message.created_at,
                ),
            )
            if role == "user":
                connection.execute(
                    "UPDATE sessions SET title = ? WHERE session_id = ? AND title = ?",
                    (_title_from_content(content), session_id, DEFAULT_SESSION_TITLE),
                )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (message.created_at, session_id),
            )
        return message
