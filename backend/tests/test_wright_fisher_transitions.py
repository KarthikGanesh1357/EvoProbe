from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evoprobe.simulation import (
    Ploidy,
    WrightFisherConfig,
    fixation_probability,
    transition_matrix,
    transition_probability,
    variance_after_generations,
)

PLOIDIES = [Ploidy.haploid, Ploidy.diploid]


@given(population_size=st.integers(1, 15), ploidy=st.sampled_from(PLOIDIES))
@settings(max_examples=50)
def test_transition_matrix_is_row_stochastic(
    population_size: int, ploidy: Ploidy
) -> None:
    config = WrightFisherConfig(population_size=population_size, ploidy=ploidy)
    matrix = transition_matrix(config)
    m = config.allele_copy_count
    assert matrix.shape == (m + 1, m + 1)
    assert np.all(matrix >= 0.0)
    assert np.allclose(matrix.sum(axis=1), 1.0)


@given(population_size=st.integers(1, 12), ploidy=st.sampled_from(PLOIDIES))
@settings(max_examples=50)
def test_boundaries_are_absorbing(population_size: int, ploidy: Ploidy) -> None:
    config = WrightFisherConfig(population_size=population_size, ploidy=ploidy)
    matrix = transition_matrix(config)
    m = config.allele_copy_count
    assert matrix[0, 0] == pytest.approx(1.0)
    assert matrix[0, 1:].sum() == pytest.approx(0.0)
    assert matrix[m, m] == pytest.approx(1.0)
    assert matrix[m, :m].sum() == pytest.approx(0.0)


def test_transition_probability_matches_binomial_formula() -> None:
    config = WrightFisherConfig.haploid(6)
    m = config.allele_copy_count
    for from_copies in range(m + 1):
        p = from_copies / m
        for to_copies in range(m + 1):
            expected = (
                math.comb(m, to_copies)
                * p**to_copies
                * (1.0 - p) ** (m - to_copies)
            )
            assert transition_probability(config, from_copies, to_copies) == pytest.approx(
                expected
            )


def test_expected_next_frequency_equals_current_frequency() -> None:
    config = WrightFisherConfig.diploid(5)
    matrix = transition_matrix(config)
    m = config.allele_copy_count
    states = np.arange(m + 1) / m
    for current in range(m + 1):
        assert float(states @ matrix[current]) == pytest.approx(states[current])


def test_one_step_variance_equals_p_times_one_minus_p_over_m() -> None:
    config = WrightFisherConfig.diploid(4)
    matrix = transition_matrix(config)
    m = config.allele_copy_count
    states = np.arange(m + 1) / m
    for current in range(m + 1):
        p = current / m
        mean = float(states @ matrix[current])
        second_moment = float((states**2) @ matrix[current])
        variance = second_moment - mean**2
        assert variance == pytest.approx(p * (1.0 - p) / m, abs=1e-12)


@pytest.mark.parametrize("generations", [0, 1, 2, 5, 10])
def test_variance_formula_matches_exact_matrix_recursion(generations: int) -> None:
    config = WrightFisherConfig.haploid(8)
    matrix = transition_matrix(config)
    m = config.allele_copy_count
    states = np.arange(m + 1) / m
    powered = np.linalg.matrix_power(matrix, generations)
    for initial in range(m + 1):
        distribution = np.zeros(m + 1)
        distribution[initial] = 1.0
        distribution = distribution @ powered
        mean = float(distribution @ states)
        variance = float(distribution @ (states**2)) - mean**2
        assert variance == pytest.approx(
            variance_after_generations(config, initial, generations), abs=1e-12
        )


def test_fixation_probability_equals_initial_frequency() -> None:
    config = WrightFisherConfig.diploid(4)
    m = config.allele_copy_count
    matrix = transition_matrix(config)
    transient = matrix[1:m, 1:m]
    to_fixation = matrix[1:m, m]
    absorption = np.linalg.solve(np.eye(m - 1) - transient, to_fixation)
    for initial in range(1, m):
        expected = initial / m
        assert absorption[initial - 1] == pytest.approx(expected, abs=1e-10)
        assert fixation_probability(config, initial) == pytest.approx(expected)


def test_neutral_variance_is_monotone_and_saturates_at_p0_one_minus_p0() -> None:
    config = WrightFisherConfig.haploid(20)
    initial = 5
    p0 = initial / config.allele_copy_count
    variances = [variance_after_generations(config, initial, t) for t in range(20)]
    assert all(
        later >= earlier
        for earlier, later in zip(variances, variances[1:], strict=False)
    )
    assert variances[-1] <= p0 * (1.0 - p0)
    assert variance_after_generations(config, initial, 10_000) == pytest.approx(
        p0 * (1.0 - p0), abs=1e-9
    )
