from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evoprobe.core.seeding import make_rng
from evoprobe.simulation import (
    MigrationConfig,
    Ploidy,
    WrightFisherConfig,
    frequency,
    migration_transition_matrix,
    migration_transition_probability,
    post_migration_frequency,
    simulate_drift,
    simulate_migration,
    simulate_migration_seeded,
    transition_matrix,
)

FRACTIONS = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)
RATES = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


@pytest.mark.parametrize(
    ("copies", "m", "q", "expected"),
    [
        (10, 0.0, 0.8, 0.5),
        (10, 1.0, 0.8, 0.8),
        (5, 0.2, 0.8, 0.36),
        (15, 0.2, 0.2, 0.64),
        (0, 0.3, 0.7, 0.21),
        (20, 0.3, 0.2, 0.76),
    ],
)
def test_post_migration_frequency_matches_formula(
    copies: int, m: float, q: float, expected: float
) -> None:
    config = MigrationConfig.haploid(20, m, q)
    assert post_migration_frequency(config, copies) == pytest.approx(expected)


def test_m_equals_one_makes_pre_sampling_frequency_equal_to_q() -> None:
    config = MigrationConfig.haploid(20, 1.0, 0.3)
    for copies in range(21):
        assert post_migration_frequency(config, copies) == pytest.approx(0.3)


def test_migration_increases_expected_frequency_when_p_less_than_q() -> None:
    config = MigrationConfig.haploid(20, 0.25, 0.8)
    assert post_migration_frequency(config, 5) > 5 / 20


def test_migration_decreases_expected_frequency_when_p_greater_than_q() -> None:
    config = MigrationConfig.haploid(20, 0.25, 0.1)
    assert post_migration_frequency(config, 15) < 15 / 20


def test_migration_does_not_change_frequency_when_p_equals_q() -> None:
    config = MigrationConfig.haploid(20, 0.4, 0.25)
    assert post_migration_frequency(config, 5) == pytest.approx(0.25)


@pytest.mark.parametrize("q", [0.0, 1.0])
def test_source_frequencies_zero_and_one_behave_correctly(q: float) -> None:
    config = MigrationConfig.haploid(10, 0.3, q)
    p = 0.4
    expected = (1.0 - 0.3) * p + 0.3 * q
    assert post_migration_frequency(config, 4) == pytest.approx(expected)


def test_zero_migration_post_frequency_equals_neutral_frequency() -> None:
    baseline = WrightFisherConfig.haploid(10)
    config = MigrationConfig(baseline, 0.0, 0.7)
    for copies in range(11):
        assert post_migration_frequency(config, copies) == frequency(baseline, copies)


@pytest.mark.parametrize(
    ("m", "q"),
    [(0.0, 0.0), (0.0, 1.0), (0.1, 0.2), (0.5, 0.8), (1.0, 0.3), (0.3, 0.0), (0.3, 1.0)],
)
def test_migration_matrix_conditional_mean_matches_post_migration_frequency(
    m: float, q: float
) -> None:
    config = MigrationConfig.haploid(8, m, q)
    matrix = migration_transition_matrix(config)
    m_count = config.allele_copy_count
    states = np.arange(m_count + 1) / m_count
    for current in range(m_count + 1):
        expected = post_migration_frequency(config, current)
        assert float(states @ matrix[current]) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("m", "q"),
    [(0.0, 0.0), (0.1, 0.2), (0.5, 0.8), (1.0, 0.3), (0.3, 0.0), (0.3, 1.0)],
)
def test_migration_matrix_conditional_variance_matches_binomial(
    m: float, q: float
) -> None:
    config = MigrationConfig.haploid(8, m, q)
    matrix = migration_transition_matrix(config)
    m_count = config.allele_copy_count
    states = np.arange(m_count + 1) / m_count
    for current in range(m_count + 1):
        p_mig = post_migration_frequency(config, current)
        mean = float(states @ matrix[current])
        second_moment = float((states**2) @ matrix[current])
        variance = second_moment - mean**2
        assert variance == pytest.approx(p_mig * (1.0 - p_mig) / m_count, abs=1e-12)


@pytest.mark.parametrize(
    ("m", "q"),
    [(0.0, 0.5), (0.1, 0.2), (1.0, 0.7), (0.3, 0.0), (0.3, 1.0)],
)
def test_migration_matrix_is_row_stochastic(m: float, q: float) -> None:
    config = MigrationConfig.haploid(10, m, q)
    matrix = migration_transition_matrix(config)
    assert np.all(matrix >= 0.0)
    assert np.allclose(matrix.sum(axis=1), 1.0)


def test_migration_transition_probability_matches_binomial_formula() -> None:
    config = MigrationConfig.haploid(6, 0.2, 0.7)
    m_count = config.allele_copy_count
    for from_copies in range(m_count + 1):
        p_mig = post_migration_frequency(config, from_copies)
        for to_copies in range(m_count + 1):
            expected = (
                math.comb(m_count, to_copies)
                * p_mig**to_copies
                * (1.0 - p_mig) ** (m_count - to_copies)
            )
            assert migration_transition_probability(
                config, from_copies, to_copies
            ) == pytest.approx(expected)


def test_zero_migration_transition_matrix_reproduces_neutral_matrix() -> None:
    baseline = WrightFisherConfig.haploid(8)
    config = MigrationConfig(baseline, 0.0, 0.9)
    np.testing.assert_array_equal(
        migration_transition_matrix(config), transition_matrix(baseline)
    )


def test_zero_migration_simulation_reproduces_neutral_drift() -> None:
    baseline = WrightFisherConfig.haploid(20)
    config = MigrationConfig(baseline, 0.0, 0.9)
    stream = ("test", "zero_migration")
    neutral = simulate_drift(baseline, 7, 40, make_rng(2024, *stream))
    migrated = simulate_migration(config, 7, 40, make_rng(2024, *stream))
    np.testing.assert_array_equal(migrated, neutral)


def test_same_seed_and_stream_are_reproducible() -> None:
    config = MigrationConfig.haploid(20, 0.05, 0.8)
    first = simulate_migration_seeded(config, 5, 30, seed=123)
    second = simulate_migration_seeded(config, 5, 30, seed=123)
    np.testing.assert_array_equal(first, second)


def test_different_seeds_diverge_for_nontrivial_migration() -> None:
    config = MigrationConfig.haploid(20, 0.05, 0.8)
    first = simulate_migration_seeded(config, 5, 30, seed=123)
    second = simulate_migration_seeded(config, 5, 30, seed=124)
    assert not np.array_equal(first, second)


def test_m_equals_one_samples_around_source_frequency() -> None:
    # With m=1, p_mig=q regardless of current state; expected mean is q.
    config = MigrationConfig.haploid(10, 1.0, 0.7)
    matrix = migration_transition_matrix(config)
    states = np.arange(11) / 10
    for current in range(11):
        assert float(states @ matrix[current]) == pytest.approx(0.7, abs=1e-12)


@given(
    population_size=st.integers(1, 20),
    m=RATES,
    q=RATES,
    generations=st.integers(0, 30),
    seed=st.integers(0, 2**31 - 1),
    initial_fraction=FRACTIONS,
)
@settings(max_examples=50)
def test_migration_trajectory_stays_within_bounds_and_starts_at_initial(
    population_size: int,
    m: float,
    q: float,
    generations: int,
    seed: int,
    initial_fraction: float,
) -> None:
    config = MigrationConfig.haploid(population_size, m, q)
    m_count = config.allele_copy_count
    initial = round(initial_fraction * m_count)
    trajectory = simulate_migration_seeded(config, initial, generations, seed=seed)
    assert trajectory.shape == (generations + 1,)
    assert np.issubdtype(trajectory.dtype, np.integer)
    assert trajectory[0] == initial
    assert np.all(trajectory >= 0)
    assert np.all(trajectory <= m_count)


def test_zero_generations_returns_only_the_initial_state() -> None:
    config = MigrationConfig.haploid(10, 0.2, 0.8)
    trajectory = simulate_migration(
        config, 4, 0, make_rng(0, "migration_zero_generations")
    )
    np.testing.assert_array_equal(trajectory, np.array([4], dtype=np.int64))


@pytest.mark.parametrize("bad_copies", [-1, 11])
def test_migration_initial_copies_must_be_within_range(bad_copies: int) -> None:
    config = MigrationConfig.haploid(10, 0.1, 0.5)
    with pytest.raises(ValueError, match="initial_copies must be between 0 and 10"):
        simulate_migration(config, bad_copies, 5, make_rng(0, "migration_validation"))


@pytest.mark.parametrize("bad_copies", [4.5, 4.0, True])
def test_migration_initial_copies_must_be_a_strict_integer(bad_copies: object) -> None:
    config = MigrationConfig.haploid(10, 0.1, 0.5)
    with pytest.raises(TypeError, match="initial_copies must be an integer"):
        simulate_migration(  # type: ignore[arg-type]
            config, bad_copies, 5, make_rng(0, "migration_validation")
        )


def test_migration_generations_must_be_non_negative() -> None:
    config = MigrationConfig.haploid(10, 0.1, 0.5)
    with pytest.raises(ValueError, match="generations must be non-negative"):
        simulate_migration(config, 5, -1, make_rng(0, "migration_validation"))


@pytest.mark.parametrize("bad_generations", [2.5, 2.0, True])
def test_migration_generations_must_be_a_strict_integer(
    bad_generations: object,
) -> None:
    config = MigrationConfig.haploid(10, 0.1, 0.5)
    with pytest.raises(TypeError, match="generations must be an integer"):
        simulate_migration(  # type: ignore[arg-type]
            config, 5, bad_generations, make_rng(0, "migration_validation")
        )


@pytest.mark.parametrize("bad_rate", [-0.1, 1.1])
def test_migration_rate_must_be_in_unit_interval(bad_rate: float) -> None:
    with pytest.raises(ValueError, match="migration_rate must be between 0 and 1"):
        MigrationConfig.haploid(10, bad_rate, 0.5)


@pytest.mark.parametrize("bad_q", [-0.1, 1.1])
def test_source_frequency_must_be_in_unit_interval(bad_q: float) -> None:
    with pytest.raises(ValueError, match="source_frequency must be between 0 and 1"):
        MigrationConfig.haploid(10, 0.1, bad_q)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_migration_parameters_must_be_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        MigrationConfig.haploid(10, bad, 0.5)
    with pytest.raises(ValueError, match="must be finite"):
        MigrationConfig.haploid(10, 0.1, bad)


@pytest.mark.parametrize("bad", [True, "0.1", None, 1j])
def test_migration_parameters_must_be_real_numbers(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a real number"):
        MigrationConfig.haploid(10, bad, 0.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a real number"):
        MigrationConfig.haploid(10, 0.1, bad)  # type: ignore[arg-type]


def test_diploid_migration_is_rejected_as_out_of_scope() -> None:
    with pytest.raises(ValueError, match="haploid-only"):
        MigrationConfig(WrightFisherConfig.diploid(10), 0.1, 0.5)


def test_migration_requires_a_wright_fisher_baseline() -> None:
    with pytest.raises(TypeError, match="baseline must be a WrightFisherConfig"):
        MigrationConfig(object(), 0.1, 0.5)  # type: ignore[arg-type]


def test_migration_config_requires_explicit_haploid_ploidy() -> None:
    config = MigrationConfig.haploid(10, 0.1, 0.5)
    assert config.baseline.ploidy is Ploidy.haploid
