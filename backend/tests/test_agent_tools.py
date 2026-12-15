"""Tests for the agent tool surface and its compact outputs."""

from __future__ import annotations

import pytest

from evoprobe.agent.tools import TOOL_SPECS, AgentToolError, dispatch_tool


def test_tool_specs_cover_the_analysis_surface() -> None:
    names = {spec["function"]["name"] for spec in TOOL_SPECS}
    assert names == {
        "list_datasets",
        "get_dataset",
        "analyze_dataset_families",
        "recommend_next_sampling",
        "analyze_combined_mechanisms",
    }


def test_get_dataset_is_compacted() -> None:
    result = dispatch_tool("get_dataset", {"dataset_id": "ltee-pykf-metagenomic"})
    assert isinstance(result, dict)
    observations = result["observations"]
    assert isinstance(observations, list)
    assert len(observations) <= 10
    assert "observations_note" in result


def test_analysis_parameter_detail_is_trimmed() -> None:
    result = dispatch_tool(
        "analyze_dataset_families", {"dataset_id": "example_surveillance"}
    )
    assert isinstance(result, dict)
    comparison = result["comparison"]
    assert isinstance(comparison, list)
    for family in comparison:
        assert isinstance(family, dict)
        assert len(family["parameter_posteriors"]) <= 2


def test_unknown_tool_raises() -> None:
    with pytest.raises(AgentToolError, match="unknown tool"):
        dispatch_tool("drop_tables", {})


def test_unexpected_arguments_raise() -> None:
    with pytest.raises(AgentToolError, match="unexpected arguments"):
        dispatch_tool("list_datasets", {"limit": 1})
