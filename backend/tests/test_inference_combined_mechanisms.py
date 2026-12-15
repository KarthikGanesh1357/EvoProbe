"""Tests for the combined-mechanism posterior and its derived diagnostics."""

from __future__ import annotations

import math

import pytest

from evoprobe.data import DatasetStore
from evoprobe.inference.analysis import analyze_dataset_combined
from evoprobe.inference.combined_mechanisms import compare_combined_models
from evoprobe.models import CombinedParameters


def test_posterior_and_marginals_are_consistent() -> None:
    record = DatasetStore().get("example_surveillance")
    result = compare_combined_models(60, record.observations, 12)
    assert math.isclose(sum(entry.posterior for entry in result.parameter_posteriors), 1.0)
    assert 0.0 <= result.all_off_posterior <= 1.0
    for probability in result.mechanism_probabilities.values():
        assert 0.0 <= probability <= 1.0
    assert result.entropy_nats >= 0.0
    assert math.isclose(result.effective_parameterizations, math.exp(result.entropy_nats))


def test_all_off_grid_gives_certainty() -> None:
    record = DatasetStore().get("example_surveillance")
    result = compare_combined_models(
        60, record.observations, 12, grid=(CombinedParameters(),)
    )
    assert result.all_off_posterior == 1.0
    assert all(probability == 0.0 for probability in result.mechanism_probabilities.values())


def test_grouped_dataset_combined_analysis_is_rejected() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    with pytest.raises(ValueError, match="grouped datasets"):
        analyze_dataset_combined(record)


def test_combined_analysis_is_reproducible() -> None:
    record = DatasetStore().get("example_surveillance")
    first = analyze_dataset_combined(record)
    second = analyze_dataset_combined(record)
    assert first.combined.log_marginal == second.combined.log_marginal
    assert first.combined.mechanism_probabilities == second.combined.mechanism_probabilities
