"""End-to-end analysis tests over the committed datasets."""

from __future__ import annotations

import math

import pytest

from evoprobe.core.provenance import Provenance
from evoprobe.data import DatasetRecord, DatasetStore
from evoprobe.inference.analysis import LTEE_FAMILY_PRIOR, MODEL_VERSION, analyze_dataset
from evoprobe.models import Hypothesis, ParameterScale


@pytest.mark.parametrize("dataset_id", ["ltee-pykf-metagenomic", "example_surveillance"])
def test_analyzes_every_committed_dataset(dataset_id: str) -> None:
    analysis = analyze_dataset(DatasetStore().get(dataset_id))
    assert analysis.dataset_id == dataset_id
    assert math.isclose(sum(analysis.comparison.posterior.values()), 1.0)
    assert analysis.model_version == MODEL_VERSION
    assert analysis.allele_copy_count == analysis.population_size


def test_real_data_carries_caveat() -> None:
    analysis = analyze_dataset(DatasetStore().get("ltee-pykf-metagenomic"))
    assert analysis.provenance is Provenance.real
    assert any("not biological validation" in warning for warning in analysis.warnings)


def test_synthetic_data_has_no_real_data_caveat() -> None:
    analysis = analyze_dataset(DatasetStore().get("example_surveillance"))
    assert not any("not biological validation" in warning for warning in analysis.warnings)


def test_analysis_is_reproducible() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    first = analyze_dataset(record)
    second = analyze_dataset(record)
    assert first.comparison.log_evidence == second.comparison.log_evidence
    assert first.comparison.posterior == second.comparison.posterior


def test_requires_initial_copies() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    metadata = record.metadata.model_copy(update={"initial_copies": None})
    incomplete = DatasetRecord(
        metadata=metadata, observations=record.observations, directory=record.directory
    )
    with pytest.raises(ValueError, match="initial_copies"):
        analyze_dataset(incomplete)


def test_rejects_diploid_dataset() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    metadata = record.metadata.model_copy(update={"ploidy": "diploid"})
    diploid = DatasetRecord(
        metadata=metadata, observations=record.observations, directory=record.directory
    )
    with pytest.raises(ValueError, match="haploid"):
        analyze_dataset(diploid)


def test_population_size_override_is_recorded() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    analysis = analyze_dataset(record, allele_copy_count=200)
    assert analysis.allele_copy_count == 200
    assert analysis.population_size == 100


def test_population_size_override_must_hold_initial_copies() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    with pytest.raises(ValueError, match="initial_copies"):
        analyze_dataset(record, allele_copy_count=10)


def test_diffusion_scale_is_recorded() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    raw = analyze_dataset(record)
    diffusion = analyze_dataset(record, scale=ParameterScale.diffusion)
    assert raw.parameter_scale == "raw"
    assert diffusion.parameter_scale == "diffusion"
    assert diffusion.comparison.grids != raw.comparison.grids


def test_design_prior_zeroes_migration() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    analysis = analyze_dataset(record, family_prior=LTEE_FAMILY_PRIOR)
    assert analysis.comparison.posterior[Hypothesis.migration] == 0.0
    assert analysis.comparison.family_prior[Hypothesis.migration] == 0.0
    assert analysis.comparison.family_prior[Hypothesis.drift] == pytest.approx(1.0 / 3.0)
