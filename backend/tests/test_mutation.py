from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evoprobe.core.seeding import make_rng
from evoprobe.simulation import (
    MutationConfig,
    Ploidy,
    SelectionConfig,
    WrightFisherConfig,
    frequency,
    mutation_transition_matrix,
    mutation_transition_probability,
    post_mutation_frequency,
    selection_transition_matrix,
    simulate_drift,
    simulate_mutation,
    simulate_mutation_seeded,
    transition_matrix,
)

FRACTIONS = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)
RATES = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


def test_mutation_equilibrium_is_u_over_u_plus_v() -> None:
    config = MutationConfig.haploid(20, 0.1, 0.3)
    assert config.mutation_equilibrium_frequency == pytest.approx(0.25)


def test_mutation_equilibrium_is_undefined_when_both_rates_are_zero() -> None:
    config = MutationConfig.haploid(20, 0.0, 0.0)
    assert config.mutation_equilibrium_frequency is None


@pytest.mark.parametrize(
    ("copies", "u", "v", "expected"),
    [
        (0, 0.1, 0.0, 0.1),
        (20, 0.0, 0.1, 0.9),
        (10, 0.0, 0.0, 0.5),
        (10, 0.2, 0.1, 0.55),
    ],
)
def test_post_mutation_frequency_matches_formula(
    copies: int, u: float, v: float, expected: float
) -> None:
    config = MutationConfig.haploid(20, u, v)
    assert post_mutation_frequency(config, copies) == pytest.approx(expected)


def test_forward_mutation_increases_frequency_when_p_is_less_than_one() -> None:
    config = MutationConfig.haploid(20, 0.1, 0.0)
    assert post_mutation_frequency(config, 10) > 10 / 20
    assert post_mutation_frequency(config, 19) > 19 / 20


def test_forward_mutation_leaves_p_one_unchanged_when_v_is_zero() -> None:
    config = MutationConfig.haploid(20, 0.1, 0.0)
    assert post_mutation_frequency(config, 20) == pytest.approx(1.0)


def test_backward_mutation_decreases_frequency_when_p_is_positive() -> None:
    config = MutationConfig.haploid(20, 0.0, 0.1)
    assert post_mutation_frequency(config, 10) < 10 / 20
    assert post_mutation_frequency(config, 1) < 1 / 20


def test_backward_mutation_leaves_p_zero_unchanged_when_u_is_zero() -> None:
    config = MutationConfig.haploid(20, 0.0, 0.1)
    assert post_mutation_frequency(config, 0) == pytest.approx(0.0)


def test_zero_mutation_post_frequency_equals_neutral_frequency() -> None:
    baseline = WrightFisherConfig.haploid(10)
    config = MutationConfig(baseline, 0.0, 0.0)
    for copies in range(11):
        assert post_mutation_frequency(config, copies) == frequency(baseline, copies)


@pytest.mark.parametrize(
    ("u", "v"),
    [
        (0.0, 0.0),
        (0.1, 0.0),
        (0.0, 0.1),
        (0.05, 0.02),
        (0.3, 0.4),
        (1.0, 1.0),
    ],
)
def test_mutation_matrix_conditional_mean_matches_post_mutation_frequency(
    u: float, v: float
) -> None:
    config = MutationConfig.haploid(8, u, v)
    matrix = mutation_transition_matrix(config)
    m = config.allele_copy_count
    states = np.arange(m + 1) / m
    for current in range(m + 1):
        expected = post_mutation_frequency(config, current)
        assert float(states @ matrix[current]) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("u", "v"),
    [
        (0.0, 0.0),
        (0.1, 0.0),
        (0.0, 0.1),
        (0.05, 0.02),
        (0.3, 0.4),
    ],
)
def test_mutation_matrix_conditional_variance_matches_binomial(
    u: float, v: float
) -> None:
    config = MutationConfig.haploid(8, u, v)
    matrix = mutation_transition_matrix(config)
    m = config.allele_copy_count
    states = np.arange(m + 1) / m
    for current in range(m + 1):
        p_mut = post_mutation_frequency(config, current)
        mean = float(states @ matrix[current])
        second_moment = float((states**2) @ matrix[current])
        variance = second_moment - mean**2
        assert variance == pytest.approx(p_mut * (1.0 - p_mut) / m, abs=1e-12)


@pytest.mark.parametrize(
    ("u", "v"),
    [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (0.1, 0.1), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
)
def test_mutation_matrix_is_row_stochastic(u: float, v: float) -> None:
    config = MutationConfig.haploid(10, u, v)
    matrix = mutation_transition_matrix(config)
    assert np.all(matrix >= 0.0)
    assert np.allclose(matrix.sum(axis=1), 1.0)


def test_mutation_transition_probability_matches_binomial_formula() -> None:
    config = MutationConfig.haploid(6, 0.1, 0.05)
    m = config.allele_copy_count
    for from_copies in range(m + 1):
        p_mut = post_mutation_frequency(config, from_copies)
        for to_copies in range(m + 1):
            expected = (
                math.comb(m, to_copies)
                * p_mut**to_copies
                * (1.0 - p_mut) ** (m - to_copies)
            )
            assert mutation_transition_probability(
                config, from_copies, to_copies
            ) == pytest.approx(expected)


def test_zero_mutation_transition_matrix_reproduces_neutral_matrix() -> None:
    baseline = WrightFisherConfig.haploid(8)
    config = MutationConfig(baseline, 0.0, 0.0)
    np.testing.assert_array_equal(mutation_transition_matrix(config), transition_matrix(baseline))


def test_zero_mutation_simulation_reproduces_neutral_drift() -> None:
    baseline = WrightFisherConfig.haploid(20)
    config = MutationConfig(baseline, 0.0, 0.0)
    stream = ("test", "zero_mutation")
    neutral = simulate_drift(baseline, 7, 40, make_rng(2024, *stream))
    mutated = simulate_mutation(config, 7, 40, make_rng(2024, *stream))
    np.testing.assert_array_equal(mutated, neutral)


def test_deterministic_equilibrium_is_fixed_point() -> None:
    config = MutationConfig.haploid(20, 0.1, 0.3)
    equilibrium_copies = 5  # p* = u/(u+v) = 0.25 for M=20
    assert post_mutation_frequency(config, equilibrium_copies) == pytest.approx(0.25)


def test_mutation_moves_frequency_toward_equilibrium_in_deterministic_map() -> None:
    config = MutationConfig.haploid(20, 0.2, 0.1)
    equilibrium = 2 / 3
    for copies in [1, 5, 10, 18]:
        p = copies / 20
        p_mut = post_mutation_frequency(config, copies)
        assert abs(p_mut - equilibrium) < abs(p - equilibrium)


def test_one_way_mutation_creates_nonzero_expected_frequency_from_loss_state() -> None:
    config = MutationConfig.haploid(10, 0.1, 0.0)
    assert post_mutation_frequency(config, 0) == pytest.approx(0.1)
    matrix = mutation_transition_matrix(config)
    assert matrix[0, 0] < 1.0


def test_one_way_backward_mutation_creates_nonzero_expected_loss_from_fixed_state() -> (
    None
):
    config = MutationConfig.haploid(10, 0.0, 0.1)
    assert post_mutation_frequency(config, 10) == pytest.approx(0.9)
    matrix = mutation_transition_matrix(config)
    assert matrix[10, 10] < 1.0


def test_same_seed_and_stream_are_reproducible() -> None:
    config = MutationConfig.haploid(20, 0.01, 0.02)
    first = simulate_mutation_seeded(config, 5, 30, seed=123)
    second = simulate_mutation_seeded(config, 5, 30, seed=123)
    np.testing.assert_array_equal(first, second)


def test_different_seeds_diverge_for_nontrivial_mutation() -> None:
    config = MutationConfig.haploid(20, 0.01, 0.02)
    first = simulate_mutation_seeded(config, 5, 30, seed=123)
    second = simulate_mutation_seeded(config, 5, 30, seed=124)
    assert not np.array_equal(first, second)


@given(
    population_size=st.integers(1, 20),
    u=RATES,
    v=RATES,
    generations=st.integers(0, 30),
    seed=st.integers(0, 2**31 - 1),
    initial_fraction=FRACTIONS,
)
@settings(max_examples=50)
def test_mutation_trajectory_stays_within_bounds_and_starts_at_initial(
    population_size: int,
    u: float,
    v: float,
    generations: int,
    seed: int,
    initial_fraction: float,
) -> None:
    config = MutationConfig.haploid(population_size, u, v)
    m = config.allele_copy_count
    initial = round(initial_fraction * m)
    trajectory = simulate_mutation_seeded(config, initial, generations, seed=seed)
    assert trajectory.shape == (generations + 1,)
    assert np.issubdtype(trajectory.dtype, np.integer)
    assert trajectory[0] == initial
    assert np.all(trajectory >= 0)
    assert np.all(trajectory <= m)


def test_zero_generations_returns_only_the_initial_state() -> None:
    config = MutationConfig.haploid(10, 0.2, 0.1)
    trajectory = simulate_mutation(config, 4, 0, make_rng(0, "mutation_zero_generations"))
    np.testing.assert_array_equal(trajectory, np.array([4], dtype=np.int64))


@pytest.mark.parametrize("bad_copies", [-1, 11])
def test_mutation_initial_copies_must_be_within_range(bad_copies: int) -> None:
    config = MutationConfig.haploid(10, 0.1, 0.1)
    with pytest.raises(ValueError, match="initial_copies must be between 0 and 10"):
        simulate_mutation(config, bad_copies, 5, make_rng(0, "mutation_validation"))


@pytest.mark.parametrize("bad_copies", [4.5, 4.0, True])
def test_mutation_initial_copies_must_be_a_strict_integer(bad_copies: object) -> None:
    config = MutationConfig.haploid(10, 0.1, 0.1)
    with pytest.raises(TypeError, match="initial_copies must be an integer"):
        simulate_mutation(  # type: ignore[arg-type]
            config, bad_copies, 5, make_rng(0, "mutation_validation")
        )


def test_mutation_generations_must_be_non_negative() -> None:
    config = MutationConfig.haploid(10, 0.1, 0.1)
    with pytest.raises(ValueError, match="generations must be non-negative"):
        simulate_mutation(config, 5, -1, make_rng(0, "mutation_validation"))


@pytest.mark.parametrize("bad_generations", [2.5, 2.0, True])
def test_mutation_generations_must_be_a_strict_integer(
    bad_generations: object,
) -> None:
    config = MutationConfig.haploid(10, 0.1, 0.1)
    with pytest.raises(TypeError, match="generations must be an integer"):
        simulate_mutation(  # type: ignore[arg-type]
            config, 5, bad_generations, make_rng(0, "mutation_validation")
        )


@pytest.mark.parametrize("bad_rate", [-0.1, 1.1])
def test_mutation_rates_must_be_in_unit_interval(bad_rate: float) -> None:
    with pytest.raises(ValueError, match="must be between 0 and 1"):
        MutationConfig.haploid(10, bad_rate, 0.0)
    with pytest.raises(ValueError, match="must be between 0 and 1"):
        MutationConfig.haploid(10, 0.0, bad_rate)


@pytest.mark.parametrize("bad_rate", [float("nan"), float("inf"), float("-inf")])
def test_mutation_rates_must_be_finite(bad_rate: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        MutationConfig.haploid(10, bad_rate, 0.0)


@pytest.mark.parametrize("bad_rate", [True, "0.1", None, 1j])
def test_mutation_rates_must_be_real_numbers(bad_rate: object) -> None:
    with pytest.raises(TypeError, match="must be a real number"):
        MutationConfig.haploid(10, bad_rate, 0.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a real number"):
        MutationConfig.haploid(10, 0.0, bad_rate)  # type: ignore[arg-type]


def test_diploid_mutation_is_rejected_as_out_of_scope() -> None:
    with pytest.raises(ValueError, match="haploid-only"):
        MutationConfig(WrightFisherConfig.diploid(10), 0.01, 0.01)


def test_mutation_requires_a_wright_fisher_baseline() -> None:
    with pytest.raises(TypeError, match="baseline must be a WrightFisherConfig"):
        MutationConfig(object(), 0.1, 0.0)  # type: ignore[arg-type]


def test_mutation_config_requires_explicit_haploid_ploidy() -> None:
    config = MutationConfig.haploid(10, 0.1, 0.0)
    assert config.baseline.ploidy is Ploidy.haploid


def test_neutral_selection_only_and_mutation_only_models_are_distinguishable() -> None:
    """Integration-level distinction at the transition-model level (no biological claim)."""
    baseline = WrightFisherConfig.haploid(10)
    selection_only = SelectionConfig(baseline, 0.2)
    mutation_only = MutationConfig(baseline, 0.05, 0.0)

    neutral = transition_matrix(baseline)
    selected = selection_transition_matrix(selection_only)
    mutated = mutation_transition_matrix(mutation_only)

    assert not np.allclose(neutral, selected)
    assert not np.allclose(neutral, mutated)
    assert not np.allclose(selected, mutated)
    assert np.allclose(selected[0], neutral[0])
    assert not np.allclose(mutated[0], neutral[0])
