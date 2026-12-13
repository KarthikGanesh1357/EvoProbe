from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evoprobe.simulation.combined import (
    CombinedConfig,
    combined_transition_matrix,
    combined_transition_probability,
    post_combined_frequency,
    simulate_combined,
    simulate_combined_seeded,
)
from evoprobe.simulation.initial_state import (
    beta_binomial_initial_state,
    initial_state_from_observation,
    initial_state_summary,
    point_mass_initial_state,
    sample_initial_copies,
)
from evoprobe.simulation.migration import MigrationConfig, migration_transition_matrix
from evoprobe.simulation.mutation import MutationConfig, mutation_transition_matrix
from evoprobe.simulation.selection import SelectionConfig, selection_transition_matrix
from evoprobe.simulation.wright_fisher import WrightFisherConfig, transition_matrix


def test_operator_order_is_mutation_migration_selection_then_drift() -> None:
    config = CombinedConfig.haploid(
        10,
        selection_coefficient=0.4,
        forward_mutation_rate=0.1,
        backward_mutation_rate=0.05,
        migration_rate=0.2,
        source_frequency=0.7,
    )
    p = 0.3
    p_mut = p * (1.0 - 0.05) + (1.0 - p) * 0.1
    p_mig = (1.0 - 0.2) * p_mut + 0.2 * 0.7
    p_sel = p_mig * (1.0 + 0.4) / (1.0 + 0.4 * p_mig)

    assert post_combined_frequency(config, 3) == pytest.approx(p_sel)


def test_combined_probability_matches_documented_binomial_kernel() -> None:
    config = CombinedConfig.haploid(
        8,
        selection_coefficient=0.03,
        forward_mutation_rate=0.01,
        backward_mutation_rate=0.02,
        migration_rate=0.05,
        source_frequency=0.8,
    )
    m = config.allele_copy_count
    for from_copies in range(m + 1):
        p_combined = post_combined_frequency(config, from_copies)
        for to_copies in range(m + 1):
            expected = (
                math.comb(m, to_copies)
                * p_combined**to_copies
                * (1.0 - p_combined) ** (m - to_copies)
            )
            assert combined_transition_probability(
                config, from_copies, to_copies
            ) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("combined_kwargs", "standalone_matrix"),
    [
        ({}, lambda baseline: transition_matrix(baseline)),
        (
            {"selection_coefficient": 0.03},
            lambda baseline: selection_transition_matrix(SelectionConfig(baseline, 0.03)),
        ),
        (
            {"forward_mutation_rate": 0.02, "backward_mutation_rate": 0.01},
            lambda baseline: mutation_transition_matrix(MutationConfig(baseline, 0.02, 0.01)),
        ),
        (
            {"migration_rate": 0.1, "source_frequency": 0.8},
            lambda baseline: migration_transition_matrix(MigrationConfig(baseline, 0.1, 0.8)),
        ),
    ],
)
def test_combined_kernel_recovers_standalone_kernels_when_other_mechanisms_off(
    combined_kwargs: dict[str, float],
    standalone_matrix: Callable[[WrightFisherConfig], np.ndarray],
) -> None:
    baseline = WrightFisherConfig.haploid(12)
    combined = CombinedConfig(baseline=baseline, **combined_kwargs)
    expected = standalone_matrix(baseline)
    assert np.allclose(combined_transition_matrix(combined), expected, rtol=1e-14, atol=1e-15)


def test_combined_kernel_changes_when_any_mechanism_is_enabled() -> None:
    baseline = WrightFisherConfig.haploid(10)
    neutral = combined_transition_matrix(CombinedConfig(baseline))
    variants = [
        combined_transition_matrix(CombinedConfig(baseline, selection_coefficient=0.03)),
        combined_transition_matrix(
            CombinedConfig(baseline, forward_mutation_rate=0.02, backward_mutation_rate=0.02)
        ),
        combined_transition_matrix(
            CombinedConfig(baseline, migration_rate=0.1, source_frequency=0.8)
        ),
    ]
    assert all(not np.allclose(neutral, variant) for variant in variants)


def test_combined_simulation_is_seeded_and_bounded() -> None:
    config = CombinedConfig.haploid(
        20,
        selection_coefficient=0.03,
        forward_mutation_rate=0.01,
        backward_mutation_rate=0.01,
        migration_rate=0.1,
        source_frequency=0.8,
    )
    first = simulate_combined_seeded(config, 4, 25, seed=17)
    second = simulate_combined_seeded(config, 4, 25, seed=17)
    other = simulate_combined_seeded(config, 4, 25, seed=18)

    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert first[0] == 4
    assert np.all(first >= 0)
    assert np.all(first <= config.allele_copy_count)


def test_combined_simulation_is_reproducible_with_raw_rng() -> None:
    config = CombinedConfig.haploid(15, selection_coefficient=0.02)
    first = simulate_combined(config, 3, 20, np.random.default_rng(7))
    second = simulate_combined(config, 3, 20, np.random.default_rng(7))
    assert np.array_equal(first, second)


@settings(max_examples=30)
@given(
    population_size=st.integers(1, 12),
    selection_coefficient=st.floats(-0.9, 0.9),
    forward_mutation_rate=st.floats(0.0, 1.0),
    backward_mutation_rate=st.floats(0.0, 1.0),
    migration_rate=st.floats(0.0, 1.0),
    source_frequency=st.floats(0.0, 1.0),
)
def test_combined_transition_matrix_is_row_stochastic(
    population_size: int,
    selection_coefficient: float,
    forward_mutation_rate: float,
    backward_mutation_rate: float,
    migration_rate: float,
    source_frequency: float,
) -> None:
    config = CombinedConfig.haploid(
        population_size,
        selection_coefficient=selection_coefficient,
        forward_mutation_rate=forward_mutation_rate,
        backward_mutation_rate=backward_mutation_rate,
        migration_rate=migration_rate,
        source_frequency=source_frequency,
    )
    matrix = combined_transition_matrix(config)
    assert matrix.shape == (population_size + 1, population_size + 1)
    assert np.all(matrix >= 0.0)
    assert np.allclose(matrix.sum(axis=1), 1.0, rtol=1e-12, atol=1e-15)


def test_invalid_combined_parameters_are_rejected() -> None:
    baseline = WrightFisherConfig.haploid(5)
    with pytest.raises(ValueError, match="greater than -1"):
        CombinedConfig(baseline, selection_coefficient=-1.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        CombinedConfig(baseline, forward_mutation_rate=1.1)
    with pytest.raises(ValueError, match="haploid-only"):
        CombinedConfig(WrightFisherConfig.diploid(5))


def test_beta_binomial_initial_state_is_normalized_and_has_expected_mean() -> None:
    m = 40
    alpha = 6.0
    beta = 14.0
    probabilities = beta_binomial_initial_state(m, alpha, beta)
    summary = initial_state_summary(probabilities, m)

    assert math.isclose(float(probabilities.sum()), 1.0, rel_tol=1e-12)
    assert summary.mean_frequency == pytest.approx(alpha / (alpha + beta))
    assert summary.polymorphism_probability > 0.99
    assert summary.polymorphism_probability == pytest.approx(
        1.0 - summary.boundary_probability
    )


def test_observed_initial_frequency_preserves_sampling_uncertainty() -> None:
    m = 40
    probabilities = initial_state_from_observation(6, 25, m)
    summary = initial_state_summary(probabilities, m)
    assert summary.mean_frequency == pytest.approx(7.0 / 27.0)
    assert summary.variance > 0.0

    larger_sample = initial_state_summary(
        initial_state_from_observation(60, 250, m), m
    )
    assert larger_sample.variance < summary.variance


def test_point_mass_initial_state_and_sampling() -> None:
    probabilities = point_mass_initial_state(10, 4)
    assert probabilities[4] == 1.0
    assert initial_state_summary(probabilities, 10).mean_frequency == pytest.approx(0.4)
    rng = np.random.default_rng(3)
    draws = [sample_initial_copies(probabilities, 10, rng) for _ in range(5)]
    assert draws == [4] * 5
