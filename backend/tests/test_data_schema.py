"""Contract tests for the canonical dataset schemas."""

from __future__ import annotations

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from pydantic import ValidationError

from evoprobe.core.provenance import Provenance
from evoprobe.data.schema import (
    Baseline,
    DatasetMetadata,
    GroundTruthMetadata,
    Observation,
    validate_observation_series,
)


def _metadata(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "dataset_id": "example",
        "name": "Example",
        "provenance": "real",
        "population_size": 100,
    }
    return {**base, **overrides}


def test_observation_accepts_counts_within_sample() -> None:
    observation = Observation(generation=5, focal_count=3, sample_size=10)
    assert (observation.generation, observation.focal_count, observation.sample_size) == (5, 3, 10)


def test_observation_rejects_counts_beyond_sample() -> None:
    with pytest.raises(ValidationError):
        Observation(generation=5, focal_count=11, sample_size=10)


@pytest.mark.parametrize(
    ("field", "value"),
    [("generation", -1), ("focal_count", -1), ("sample_size", 0)],
)
def test_observation_rejects_invalid_numbers(field: str, value: int) -> None:
    payload: dict[str, object] = {
        "generation": 0,
        "focal_count": 0,
        "sample_size": 1,
        field: value,
    }
    with pytest.raises(ValidationError):
        Observation.model_validate(payload)


def test_baseline_defaults_to_generation_zero() -> None:
    assert Baseline(focal_count=1, sample_size=2).generation == 0


def test_metadata_allele_copy_count_by_ploidy() -> None:
    haploid = DatasetMetadata.model_validate(_metadata(ploidy="haploid", population_size=40))
    diploid = DatasetMetadata.model_validate(_metadata(ploidy="diploid", population_size=40))
    assert haploid.allele_copy_count == 40
    assert diploid.allele_copy_count == 80


def test_metadata_rejects_initial_copies_above_population() -> None:
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(
            _metadata(ploidy="haploid", population_size=10, initial_copies=11)
        )


def test_metadata_rejects_invalid_id() -> None:
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(_metadata(dataset_id="Bad Id"))


def test_metadata_rejects_path_in_observations_file() -> None:
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(_metadata(observations_file="../secret.csv"))


def test_metadata_rejects_unordered_candidates() -> None:
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(_metadata(candidate_generations=[10, 5]))


def test_metadata_rejects_duplicate_candidates() -> None:
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(_metadata(candidate_generations=[5, 5]))


def test_metadata_rejects_negative_candidates() -> None:
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(_metadata(candidate_generations=[-1, 5]))


def test_metadata_rejects_checksum_path() -> None:
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(_metadata(checksums={"../x": "abc"}))


def test_ground_truth_requires_synthetic_provenance() -> None:
    with pytest.raises(ValidationError):
        GroundTruthMetadata(
            dataset_id="x",
            provenance=Provenance.real,
            seed=1,
            true_generating_hypothesis="drift",
        )


def test_series_requires_increasing_generations() -> None:
    repeated = Observation(generation=5, focal_count=0, sample_size=1)
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_observation_series((repeated, repeated))


def test_series_requires_observations() -> None:
    with pytest.raises(ValueError, match="at least one observation"):
        validate_observation_series(())


def test_grouped_series_allows_repeated_generations_across_groups() -> None:
    observations = (
        Observation(generation=1, focal_count=0, sample_size=2, group="a"),
        Observation(generation=1, focal_count=1, sample_size=2, group="b"),
        Observation(generation=2, focal_count=1, sample_size=2, group="a"),
    )
    validate_observation_series(observations)


def test_grouped_series_rejects_duplicate_generation_within_group() -> None:
    observations = (
        Observation(generation=1, focal_count=0, sample_size=2, group="a"),
        Observation(generation=1, focal_count=1, sample_size=2, group="a"),
    )
    with pytest.raises(ValueError, match="group 'a'"):
        validate_observation_series(observations)


def test_mixed_grouped_and_ungrouped_series_rejected() -> None:
    observations = (
        Observation(generation=1, focal_count=0, sample_size=2),
        Observation(generation=1, focal_count=1, sample_size=2, group="b"),
    )
    with pytest.raises(ValueError, match="all ungrouped or all assigned"):
        validate_observation_series(observations)


@given(
    generation=st.integers(min_value=0, max_value=10_000),
    sample_size=st.integers(min_value=1, max_value=10_000),
    focal_count=st.integers(min_value=0, max_value=10_000),
)
def test_observation_json_round_trip(
    generation: int, sample_size: int, focal_count: int
) -> None:
    assume(focal_count <= sample_size)
    observation = Observation(
        generation=generation, focal_count=focal_count, sample_size=sample_size
    )
    assert Observation.model_validate_json(observation.model_dump_json()) == observation
