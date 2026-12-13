from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evoprobe.core.seeding import make_rng
from evoprobe.simulation import (
    Ploidy,
    SelectionConfig,
    WrightFisherConfig,
    frequency,
    post_selection_frequency,
    selection_transition_matrix,
    selection_transition_probability,
    simulate_drift,
    simulate_selection,
    simulate_selection_seeded,
    transition_matrix,
)

FRACTIONS = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)
SELECTION_COEFFICIENTS = st.floats(
    min_value=-0.99, max_value=2.0, allow_nan=False, allow_infinity=False
)


def test_focal_relative_fitness_is_one_plus_selection_coefficient() -> None:
    config = SelectionConfig.haploid(20, 0.15)
    assert config.focal_relative_fitness == pytest.approx(1.15)
    assert config.allele_copy_count == 20


@pytest.mark.parametrize(
    ("copies", "coefficient", "expected"),
    [
        (0, 0.2, 0.0),
        (10, 0.0, 0.5),
        (10, 0.2, 0.5454545454545454),
        (10, -0.2, 0.4444444444444444),
        (20, 0.2, 1.0),
    ],
)
def test_post_selection_frequency_matches_formula(
    copies: int, coefficient: float, expected: float
) -> None:
    config = SelectionConfig.haploid(20, coefficient)
    assert post_selection_frequency(config, copies) == pytest.approx(expected)


@pytest.mark.parametrize("coefficient", [0.01, 0.1, 0.5])
def test_positive_selection_increases_interior_frequency(
    coefficient: float,
) -> None:
    config = SelectionConfig.haploid(20, coefficient)
    assert post_selection_frequency(config, 5) > 5 / 20


@pytest.mark.parametrize("coefficient", [-0.5, -0.1, -0.01])
def test_negative_selection_decreases_interior_frequency(
    coefficient: float,
) -> None:
    config = SelectionConfig.haploid(20, coefficient)
    assert post_selection_frequency(config, 5) < 5 / 20


def test_zero_selection_post_frequency_equals_neutral_frequency() -> None:
    baseline = WrightFisherConfig.haploid(10)
    config = SelectionConfig(baseline, 0.0)
    for copies in range(11):
        assert post_selection_frequency(config, copies) == frequency(
            baseline, copies
        )


@pytest.mark.parametrize("coefficient", [-0.5, -0.1, 0.0, 0.1, 0.5])
def test_selection_matrix_conditional_mean_equals_selected_frequency(
    coefficient: float,
) -> None:
    config = SelectionConfig.haploid(8, coefficient)
    matrix = selection_transition_matrix(config)
    m = config.allele_copy_count
    states = np.arange(m + 1) / m
    for current in range(m + 1):
        expected = post_selection_frequency(config, current)
        assert float(states @ matrix[current]) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("coefficient", [-0.5, 0.0, 0.25])
def test_selection_matrix_conditional_variance_matches_binomial(
    coefficient: float,
) -> None:
    config = SelectionConfig.haploid(8, coefficient)
    matrix = selection_transition_matrix(config)
    m = config.allele_copy_count
    states = np.arange(m + 1) / m
    for current in range(m + 1):
        p_selected = post_selection_frequency(config, current)
        mean = float(states @ matrix[current])
        second_moment = float((states**2) @ matrix[current])
        variance = second_moment - mean**2
        assert variance == pytest.approx(
            p_selected * (1.0 - p_selected) / m, abs=1e-12
        )


@pytest.mark.parametrize("coefficient", [-0.75, 0.0, 1.5])
def test_selection_matrix_is_row_stochastic(coefficient: float) -> None:
    config = SelectionConfig.haploid(12, coefficient)
    matrix = selection_transition_matrix(config)
    assert np.all(matrix >= 0.0)
    assert np.allclose(matrix.sum(axis=1), 1.0)


@pytest.mark.parametrize("coefficient", [-0.5, 0.0, 0.3])
def test_selection_boundaries_are_absorbing(coefficient: float) -> None:
    config = SelectionConfig.haploid(10, coefficient)
    matrix = selection_transition_matrix(config)
    m = config.allele_copy_count
    assert matrix[0, 0] == pytest.approx(1.0)
    assert matrix[0, 1:].sum() == pytest.approx(0.0)
    assert matrix[m, m] == pytest.approx(1.0)
    assert matrix[m, :m].sum() == pytest.approx(0.0)


def test_selection_transition_probability_uses_selected_frequency() -> None:
    config = SelectionConfig.haploid(6, -0.3)
    m = config.allele_copy_count
    for from_copies in range(m + 1):
        p_selected = post_selection_frequency(config, from_copies)
        for to_copies in range(m + 1):
            expected = (
                math.comb(m, to_copies)
                * p_selected**to_copies
                * (1.0 - p_selected) ** (m - to_copies)
            )
            assert selection_transition_probability(
                config, from_copies, to_copies
            ) == pytest.approx(expected)


def test_zero_selection_transition_matrix_reproduces_neutral_matrix() -> None:
    baseline = WrightFisherConfig.haploid(8)
    config = SelectionConfig(baseline, 0.0)
    np.testing.assert_array_equal(
        selection_transition_matrix(config),
        transition_matrix(baseline),
    )


def test_zero_selection_simulation_reproduces_neutral_drift() -> None:
    baseline = WrightFisherConfig.haploid(20)
    config = SelectionConfig(baseline, 0.0)
    stream = ("test", "zero_selection")
    neutral = simulate_drift(baseline, 7, 40, make_rng(2024, *stream))
    selected = simulate_selection(config, 7, 40, make_rng(2024, *stream))
    np.testing.assert_array_equal(selected, neutral)


@pytest.mark.parametrize("coefficient", [-0.5, 0.0, 0.5])
def test_selection_simulation_from_absorbing_states_never_changes(
    coefficient: float,
) -> None:
    config = SelectionConfig.haploid(10, coefficient)
    m = config.allele_copy_count
    for initial in (0, m):
        trajectory = simulate_selection(
            config, initial, 50, make_rng(7, "selection_absorbing")
        )
        assert np.all(trajectory == initial)


@given(
    population_size=st.integers(1, 20),
    coefficient=SELECTION_COEFFICIENTS,
    generations=st.integers(0, 30),
    seed=st.integers(0, 2**31 - 1),
    initial_fraction=FRACTIONS,
)
@settings(max_examples=50)
def test_selection_trajectory_stays_within_bounds_and_starts_at_initial(
    population_size: int,
    coefficient: float,
    generations: int,
    seed: int,
    initial_fraction: float,
) -> None:
    config = SelectionConfig.haploid(population_size, coefficient)
    m = config.allele_copy_count
    initial = round(initial_fraction * m)
    trajectory = simulate_selection_seeded(
        config, initial, generations, seed=seed
    )
    assert trajectory.shape == (generations + 1,)
    assert np.issubdtype(trajectory.dtype, np.integer)
    assert trajectory[0] == initial
    assert np.all(trajectory >= 0)
    assert np.all(trajectory <= m)


@given(
    population_size=st.integers(1, 15),
    coefficient=SELECTION_COEFFICIENTS,
    generations=st.integers(0, 25),
    seed=st.integers(0, 2**31 - 1),
    initial_fraction=FRACTIONS,
)
@settings(max_examples=40)
def test_selection_same_seed_and_config_are_reproducible(
    population_size: int,
    coefficient: float,
    generations: int,
    seed: int,
    initial_fraction: float,
) -> None:
    config = SelectionConfig.haploid(population_size, coefficient)
    initial = round(initial_fraction * config.allele_copy_count)
    first = simulate_selection_seeded(config, initial, generations, seed=seed)
    second = simulate_selection_seeded(config, initial, generations, seed=seed)
    np.testing.assert_array_equal(first, second)


def test_zero_generations_returns_only_the_initial_state() -> None:
    config = SelectionConfig.haploid(10, 0.5)
    trajectory = simulate_selection(
        config, 4, 0, make_rng(0, "selection_zero_generations")
    )
    np.testing.assert_array_equal(trajectory, np.array([4], dtype=np.int64))


@pytest.mark.parametrize("bad_copies", [-1, 11])
def test_selection_initial_copies_must_be_within_range(bad_copies: int) -> None:
    config = SelectionConfig.haploid(10, 0.1)
    with pytest.raises(ValueError, match="initial_copies must be between 0 and 10"):
        simulate_selection(
            config, bad_copies, 5, make_rng(0, "selection_validation")
        )


@pytest.mark.parametrize("bad_copies", [4.5, 4.0, True])
def test_selection_initial_copies_must_be_a_strict_integer(
    bad_copies: object,
) -> None:
    config = SelectionConfig.haploid(10, 0.1)
    with pytest.raises(TypeError, match="initial_copies must be an integer"):
        simulate_selection(  # type: ignore[arg-type]
            config, bad_copies, 5, make_rng(0, "selection_validation")
        )


def test_selection_generations_must_be_non_negative() -> None:
    config = SelectionConfig.haploid(10, 0.1)
    with pytest.raises(ValueError, match="generations must be non-negative"):
        simulate_selection(
            config, 5, -1, make_rng(0, "selection_validation")
        )


@pytest.mark.parametrize("bad_generations", [2.5, 2.0, True])
def test_selection_generations_must_be_a_strict_integer(
    bad_generations: object,
) -> None:
    config = SelectionConfig.haploid(10, 0.1)
    with pytest.raises(TypeError, match="generations must be an integer"):
        simulate_selection(  # type: ignore[arg-type]
            config, 5, bad_generations, make_rng(0, "selection_validation")
        )


@pytest.mark.parametrize("bad_coefficient", [-1.0, -1.5])
def test_selection_coefficient_must_be_greater_than_minus_one(
    bad_coefficient: float,
) -> None:
    with pytest.raises(ValueError, match="must be greater than -1"):
        SelectionConfig.haploid(10, bad_coefficient)


@pytest.mark.parametrize(
    "bad_coefficient", [float("nan"), float("inf"), float("-inf")]
)
def test_selection_coefficient_must_be_finite(bad_coefficient: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        SelectionConfig.haploid(10, bad_coefficient)


@pytest.mark.parametrize("bad_coefficient", [True, "0.1", None])
def test_selection_coefficient_must_be_a_real_number(
    bad_coefficient: object,
) -> None:
    with pytest.raises(TypeError, match="must be a real number"):
        SelectionConfig.haploid(10, bad_coefficient)  # type: ignore[arg-type]


def test_diploid_selection_is_rejected_as_out_of_scope() -> None:
    with pytest.raises(ValueError, match="haploid-only"):
        SelectionConfig(WrightFisherConfig.diploid(10), 0.1)


def test_selection_requires_a_wright_fisher_baseline() -> None:
    with pytest.raises(TypeError, match="baseline must be a WrightFisherConfig"):
        SelectionConfig(object(), 0.1)  # type: ignore[arg-type]


def test_selection_config_requires_explicit_haploid_ploidy() -> None:
    config = SelectionConfig.haploid(10, 0.1)
    assert config.baseline.ploidy is Ploidy.haploid
