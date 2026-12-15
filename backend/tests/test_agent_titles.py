"""Tests for best-effort session title generation."""

from __future__ import annotations

from evoprobe.agent.providers import ChatDelta, ScriptedChatModel
from evoprobe.agent.titles import generate_title


def test_generates_clean_title() -> None:
    model = ScriptedChatModel(turns=[(ChatDelta(content='"LTEE mechanism comparison."'),)])
    assert generate_title(model, "Compare mechanisms") == "LTEE mechanism comparison"


def test_falls_back_when_model_fails() -> None:
    assert generate_title(ScriptedChatModel(turns=[]), "anything") is None


def test_falls_back_on_empty_output() -> None:
    model = ScriptedChatModel(turns=[(ChatDelta(content="   "),)])
    assert generate_title(model, "anything") is None


def test_uses_first_non_empty_line() -> None:
    model = ScriptedChatModel(turns=[(ChatDelta(content="\n\nMigration signal\nmore"),)])
    assert generate_title(model, "anything") == "Migration signal"
