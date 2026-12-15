"""Tests for the pure MCP tool implementations and server registration."""

from __future__ import annotations

import pytest

from evoprobe.data import DatasetError
from evoprobe.mcp import service


def test_list_datasets_includes_committed_data() -> None:
    ids = {entry["dataset_id"] for entry in service.list_datasets()}
    assert {"ltee-pykf-metagenomic", "example_surveillance"} <= ids


def test_get_dataset_returns_grouped_detail() -> None:
    detail = service.get_dataset("ltee-pykf-metagenomic")
    assert detail["provenance"] == "real"
    assert detail["group_count"] == 12
    assert len(detail["observations"]) == 240


def test_get_dataset_unknown_raises() -> None:
    with pytest.raises(DatasetError):
        service.get_dataset("nope")


def test_analyze_dataset_families_returns_normalized_posterior() -> None:
    result = service.analyze_dataset_families("example_surveillance")
    posterior = [entry["posterior"] for entry in result["comparison"]]
    assert sum(posterior) == pytest.approx(1.0)
    assert result["diagnostics"]["warnings"]


def test_analyze_dataset_families_records_scale() -> None:
    result = service.analyze_dataset_families("example_surveillance", scale="diffusion")
    assert result["parameter_scale"] == "diffusion"


def test_recommend_next_sampling_uses_candidates() -> None:
    result = service.recommend_next_sampling("example_surveillance")
    generations = {candidate["generation"] for candidate in result["candidates"]}
    assert result["recommended_generation"] in generations


def test_analyze_combined_mechanisms_reports_activation_probabilities() -> None:
    result = service.analyze_combined_mechanisms("example_surveillance")
    assert set(result["mechanism_probabilities"]) == {
        "mutation",
        "migration",
        "selection",
    }
    assert 0.0 <= result["all_off_posterior"] <= 1.0


def test_server_registers_without_error() -> None:
    pytest.importorskip("mcp")
    from evoprobe.mcp.server import server

    assert server is not None
