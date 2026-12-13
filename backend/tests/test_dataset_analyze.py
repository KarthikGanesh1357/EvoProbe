"""Tests for the /api/v1/dataset/analyze endpoint."""
from typing import Any

import pytest

from evoprobe.api.schemas import DatasetAnalysisResponse


def _make_dataset_response() -> DatasetAnalysisResponse:
    """Minimal DatasetAnalysisResponse for serialization testing."""
    from evoprobe.api.schemas import ParameterEstimates, MapState
    return DatasetAnalysisResponse(
        provenance="synthetic",
        run_metadata={
            "provenance": "synthetic",
            "seed": 42,
            "model_version": "test",
            "code_version": "test",
            "created_at": "2026-01-01T00:00:00+00:00",
            "config": {},
        },
        dataset_id="test",
        dataset_name="Test Dataset",
        generating_model="selection",
        generating_parameters={"s": 0.02},
        latent_trajectory=[],
        observations=[],
        model_comparison=[],
        mechanism_probabilities={"mutation": 0.0, "migration": 0.0, "selection": 1.0, "all_inactive": 0.0},
        parameter_estimates=ParameterEstimates(
            selection_coefficient=MapState(values=[], probabilities=[]),
            forward_mutation_rate=MapState(values=[], probabilities=[]),
            backward_mutation_rate=MapState(values=[], probabilities=[]),
            migration_rate=MapState(values=[], probabilities=[]),
            source_frequency=MapState(values=[], probabilities=[]),
        ),
        posterior_summary={"max_posterior": 1.0, "posterior_entropy": 0.0, "effective_parameterizations": 1, "all_off_posterior": 0.0},
        parameter_summaries=[],
        eig_candidates=[],
        recommendation={"generation": 0, "eig": 0.0, "tied_for_maximum": False, "near_tied_for_maximum": False, "note": ""},
        eig_tolerances={"tie_tolerance": 0.05, "near_tie_tolerance": 0.02, "numerical_note": ""},
        warnings=[],
        assumptions=[],
        input={"future_sample_size": None, "generations": [], "sample_size": 0, "candidate_generations": []},
    )


def test_dataset_response_serialization():
    """Test that DatasetAnalysisResponse can be instantiated and serialized."""
    response = _make_dataset_response()
    data = response.model_dump(mode="json")
    assert "provenance" in data
    assert "dataset_id" in data
    assert "mechanism_probabilities" in data
    assert "parameter_estimates" in data
    assert "eig_candidates" in data
    assert "recommendation" in data
    assert "eig_tolerances" in data
    assert "warnings" in data
    assert "assumptions" in data
    assert "input" in data
    assert "posterior_summary" in data
    assert "parameter_summaries" in data
    assert "model_comparison" in data
    assert "generating_model" in data


def test_dataset_response_with_ara1():
    """Test DatasetAnalysisResponse with ara-1 dataset field values."""
    from evoprobe.api.schemas import ParameterEstimates, MapState
    from evoprobe.inference.hmm import Hypothesis
    response = DatasetAnalysisResponse(
        provenance="real",
        run_metadata={
            "provenance": "real",
            "seed": 0,
            "model_version": "dataset-combined-1",
            "code_version": "2024.06.01",
            "created_at": "2026-01-01T00:00:00+00:00",
            "config": {},
        },
        dataset_id="ara-1",
        dataset_name="Ara-1 LTEE E. coli surveillance dataset",
        generating_model="drift",
        generating_parameters={},
        latent_trajectory=[],
        observations=[],
        model_comparison=[],
        mechanism_probabilities={"mutation": 0.0, "migration": 0.0, "selection": 0.0, "all_inactive": 1.0},
        parameter_estimates=ParameterEstimates(
            selection_coefficient=MapState(values=[], probabilities=[]),
            forward_mutation_rate=MapState(values=[], probabilities=[]),
            backward_mutation_rate=MapState(values=[], probabilities=[]),
            migration_rate=MapState(values=[], probabilities=[]),
            source_frequency=MapState(values=[], probabilities=[]),
        ),
        posterior_summary={"max_posterior": 1.0, "posterior_entropy": 0.0, "effective_parameterizations": 1, "all_off_posterior": 1.0},
        parameter_summaries=[],
        eig_candidates=[],
        recommendation={"generation": 0, "eig": 0.0, "tied_for_maximum": False, "near_tied_for_maximum": False, "note": "No inference performed (drift-only model)"},
        eig_tolerances={"tie_tolerance": 0.05, "near_tie_tolerance": 0.02, "numerical_note": ""},
        warnings=["Results are conditional on metadata assumptions (source, license, version, access date, and PROVENANCE.md). Some metadata values could not be fully verified against source data."],
        assumptions=["Results are conditional on metadata assumptions (source, license, version, access date, and PROVENANCE.md). Some metadata values could not be fully verified against source data."],
        input={"future_sample_size": None, "generations": [], "sample_size": 0, "candidate_generations": []},
    )
    data = response.model_dump(mode="json")
    assert data["provenance"] == "real"
    assert data["dataset_id"] == "ara-1"
    assert data["mechanism_probabilities"]["all_inactive"] == 1.0
    assert "metadata assumptions" in " ".join(data["warnings"])


def test_dataset_response_with_ltee():
    """Test DatasetAnalysisResponse with ltee dataset field values."""
    from eviprobe.api.schemas import ParameterEstimates, MapState
    from evoprobe.inference.hmm import Hypothesis
    response = DatasetAnalysisResponse(
        provenance="real",
        run_metadata={
            "provenance": "real",
            "seed": 0,
            "model_version": "dataset-combined-1",
            "code_version": "2024.06.01",
            "created_at": "2026-01-01T00:00:00+00:00",
            "config": {},
        },
        dataset_id="ltee",
        dataset_name="LTEE E. coli mutation-rate surveillance dataset",
        generating_model="mutation",
        generating_parameters={},
        latent_trajectory=[],
        observations=[],
        model_comparison=[],
        mechanism_probabilities={"mutation": 1.0, "migration": 0.0, "selection": 0.0, "all_inactive": 0.0},
        parameter_estimates=ParameterEstimates(
            selection_coefficient=MapState(values=[], probabilities=[]),
            forward_mutation_rate=MapState(values=[], probabilities=[]),
            backward_mutation_rate=MapState(values=[], probabilities=[]),
            migration_rate=MapState(values=[], probabilities=[]),
            source_frequency=MapState(values=[], probabilities=[]),
        ),
        posterior_summary={"max_posterior": 1.0, "posterior_entropy": 0.0, "effective_parameterizations": 1, "all_off_posterior": 0.0},
        parameter_summaries=[],
        eig_candidates=[],
        recommendation={"generation": 0, "eig": 0.0, "tied_for_maximum": False, "near_tied_for_maximum": False, "note": ""},
        eig_tolerances={"tie_tolerance": 0.05, "near_tie_tolerance": 0.02, "numerical_note": ""},
        warnings=["Results are conditional on metadata assumptions (source, license, version, access date, and PROVENANCE.md). Some metadata values could not be fully verified against source data."],
        assumptions=["Results are conditional on metadata assumptions (source, license, version, access date, and PROVENANCE.md). Some metadata values could not be fully verified against source data."],
        input={"future_sample_size": None, "generations": [], "sample_size": 0, "candidate_generations": []},
    )
    data = response.model_dump(mode="json")
    assert data["provenance"] == "real"
    assert data["dataset_id"] == "ltee"
    assert data["mechanism_probabilities"]["mutation"] == 1.0


def test_dataset_response_with_synthetic():
    """Test DatasetAnalysisResponse with synthetic dataset field values."""
    from eviprobe.api.schemas import ParameterEstimates, MapState
    response = _make_dataset_response()
    response.provenance = "synthetic"
    response.dataset_id = "example_surveillance"
    response.dataset_name = "Synthetic selection surveillance example"
    data = response.model_dump(mode="json")
    assert data["provenance"] == "synthetic"
    assert "synthetic demonstration" in " ".join(data["assumptions"])


def test_mechanism_probabilities_normalization():
    """Test that mechanism probabilities sum to 1.0 (or close to it)."""
    from eviprobe.api.schemas import ParameterEstimates, MapState
    response = _make_dataset_response()
    mech_probs = response.mechanism_probabilities
    total = sum(mech_probs.values())
    assert abs(total - 1.0) < 0.01, f"Mechanism probabilities should sum to ~1.0, got {total}"
