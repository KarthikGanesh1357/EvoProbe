from __future__ import annotations

import pytest

from evoprobe.simulation import Ploidy, WrightFisherConfig, frequency


def test_haploid_copy_count_equals_population_size() -> None:
    config = WrightFisherConfig.haploid(10)
    assert config.population_size == 10
    assert config.ploidy is Ploidy.haploid
    assert config.allele_copy_count == 10
    assert config.effective_population_size == 10


def test_diploid_copy_count_is_twice_population_size() -> None:
    config = WrightFisherConfig.diploid(10)
    assert config.population_size == 10
    assert config.ploidy is Ploidy.diploid
    assert config.allele_copy_count == 20
    assert config.effective_population_size == 20


def test_ploidy_is_required_so_diploidy_is_never_silent() -> None:
    with pytest.raises(TypeError):
        WrightFisherConfig(population_size=10)  # type: ignore[call-arg]


def test_raw_integer_ploidy_is_rejected_as_ambiguous() -> None:
    with pytest.raises(ValueError, match="ploidy must be a Ploidy value"):
        WrightFisherConfig(population_size=10, ploidy=2)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_size", [0, -1])
def test_population_size_must_be_positive(bad_size: int) -> None:
    with pytest.raises(ValueError, match="population_size must be a positive integer"):
        WrightFisherConfig.haploid(bad_size)


@pytest.mark.parametrize("bad_size", [10.5, 10.0, True])
def test_population_size_must_be_a_strict_integer(bad_size: object) -> None:
    with pytest.raises(TypeError, match="population_size must be an integer"):
        WrightFisherConfig(  # type: ignore[arg-type]
            population_size=bad_size, ploidy=Ploidy.haploid
        )


def test_frequency_maps_allele_copies_to_the_unit_interval() -> None:
    config = WrightFisherConfig.haploid(8)
    assert frequency(config, 0) == 0.0
    assert frequency(config, 4) == 0.5
    assert frequency(config, 8) == 1.0


@pytest.mark.parametrize("bad_copies", [-1, 9])
def test_frequency_rejects_out_of_range_copy_counts(bad_copies: int) -> None:
    config = WrightFisherConfig.haploid(8)
    with pytest.raises(ValueError, match="copies must be between 0 and 8"):
        frequency(config, bad_copies)
