"""Tests for hierarchical comparison across replicate groups."""

from __future__ import annotations

import math

import pytest

from evoprobe.data import DatasetRecord, DatasetStore, Observation
from evoprobe.inference.analysis import analyze_dataset
from evoprobe.inference.comparison import compare_models
from evoprobe.inference.filter import forward_filter
from evoprobe.inference.hierarchical import (
    compare_models_hierarchical,
    split_groups,
)
from evoprobe.models import Hypothesis, transition_matrix


def _record(groups: tuple[str, ...] = ("a", "b")) -> DatasetRecord:
    base = DatasetStore().get("example_surveillance")
    observations = tuple(
        Observation(
            generation=observation.generation,
            focal_count=observation.focal_count,
            sample_size=observation.sample_size,
            group=group,
        )
        for group in groups
        for observation in base.observations
    )
    metadata = base.metadata.model_copy(update={"dataset_id": "grouped"})
    return DatasetRecord(
        metadata=metadata, observations=observations, directory=base.directory
    )


def test_split_groups_preserves_first_seen_order() -> None:
    groups = split_groups(_record(("b", "a")).observations, initial_copies=12)
    assert [group.group for group in groups] == ["b", "a"]
    assert all(len(group.observations) == 7 for group in groups)


def test_single_group_matches_flat_comparison() -> None:
    base = DatasetStore().get("example_surveillance")
    hierarchical = compare_models_hierarchical(
        60, split_groups(base.observations, initial_copies=12)
    )
    flat = compare_models(60, base.observations, 12)
    assert hierarchical.log_evidence == pytest.approx(flat.log_evidence)
    assert hierarchical.posterior == pytest.approx(flat.posterior)


def test_two_group_evidence_is_sum_of_group_likelihoods() -> None:
    record = _record()
    groups = split_groups(record.observations, initial_copies=12)
    result = compare_models_hierarchical(60, groups)
    matrix = transition_matrix(60, Hypothesis.drift, ())
    expected = sum(
        forward_filter(matrix, group.observations, 12).log_likelihood for group in groups
    )
    assert result.log_evidence[Hypothesis.drift] == pytest.approx(expected)


def test_grouped_analysis_reports_groups_and_warning() -> None:
    analysis = analyze_dataset(_record())
    assert analysis.groups == 2
    assert any("hierarchical" in warning for warning in analysis.warnings)
    assert math.isclose(sum(analysis.comparison.posterior.values()), 1.0)


def test_ungrouped_analysis_reports_one_group() -> None:
    analysis = analyze_dataset(DatasetStore().get("example_surveillance"))
    assert analysis.groups == 1


def test_hierarchical_rejects_empty_groups() -> None:
    with pytest.raises(ValueError, match="group"):
        compare_models_hierarchical(10, ())
