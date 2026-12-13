from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evoprobe.core.provenance import Provenance, RunMetadata
from evoprobe.core.seeding import make_rng
from evoprobe.simulation import (
    Ploidy,
    WrightFisherConfig,
    simulate_drift,
    simulate_drift_seeded,
    variance_after_generations,
)

PLOIDIES = [Ploidy.haploid, Ploidy.diploid]
FRACTIONS = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)


@given(
    population_size=st.integers(1, 20),
    ploidy=st.sampled_from(PLOIDIES),
    generations=st.integers(0, 30),
    seed=st.integers(0, 2**31 - 1),
    initial_fraction=FRACTIONS,
)
@settings(max_examples=50)
def test_trajectory_stays_within_bounds_and_starts_at_initial(
    population_size: int,
    ploidy: Ploidy,
    generations: int,
    seed: int,
    initial_fraction: float,
) -> None:
    config = WrightFisherConfig(population_size=population_size, ploidy=ploidy)
    m = config.allele_copy_count
    initial = round(initial_fraction * m)
    trajectory = simulate_drift_seeded(config, initial, generations, seed=seed)
    assert trajectory.shape == (generations + 1,)
    assert np.issubdtype(trajectory.dtype, np.integer)
    assert trajectory[0] == initial
    assert np.all(trajectory >= 0)
    assert np.all(trajectory <= m)


@given(
    population_size=st.integers(1, 15),
    ploidy=st.sampled_from(PLOIDIES),
    generations=st.integers(0, 25),
    seed=st.integers(0, 2**31 - 1),
    initial_fraction=FRACTIONS,
)
@settings(max_examples=40)
def test_same_seed_and_config_are_reproducible(
    population_size: int,
    ploidy: Ploidy,
    generations: int,
    seed: int,
    initial_fraction: float,
) -> None:
    config = WrightFisherConfig(population_size=population_size, ploidy=ploidy)
    initial = round(initial_fraction * config.allele_copy_count)
    first = simulate_drift_seeded(config, initial, generations, seed=seed)
    second = simulate_drift_seeded(config, initial, generations, seed=seed)
    np.testing.assert_array_equal(first, second)


def test_absorbing_initial_states_never_change() -> None:
    config = WrightFisherConfig.haploid(10)
    m = config.allele_copy_count
    for initial in (0, m):
        trajectory = simulate_drift(config, initial, 50, make_rng(7, "simulation"))
        assert np.all(trajectory == initial)


@pytest.mark.parametrize("bad_copies", [4.5, 4.0, True])
def test_initial_copies_must_be_a_strict_integer(bad_copies: object) -> None:
    config = WrightFisherConfig.haploid(10)
    with pytest.raises(TypeError, match="initial_copies must be an integer"):
        simulate_drift(  # type: ignore[arg-type]
            config, bad_copies, 5, make_rng(0, "validation")
        )


@pytest.mark.parametrize("bad_copies", [-1, 11])
def test_initial_copies_must_be_within_range(bad_copies: int) -> None:
    config = WrightFisherConfig.haploid(10)
    with pytest.raises(ValueError, match="initial_copies must be between 0 and 10"):
        simulate_drift(config, bad_copies, 5, make_rng(0, "validation"))


@pytest.mark.parametrize("bad_generations", [2.5, 2.0, True])
def test_generations_must_be_a_strict_integer(bad_generations: object) -> None:
    config = WrightFisherConfig.haploid(10)
    with pytest.raises(TypeError, match="generations must be an integer"):
        simulate_drift(  # type: ignore[arg-type]
            config, 5, bad_generations, make_rng(0, "validation")
        )


def test_generations_must_be_non_negative() -> None:
    config = WrightFisherConfig.haploid(10)
    with pytest.raises(ValueError, match="generations must be non-negative"):
        simulate_drift(config, 5, -1, make_rng(0, "validation"))


def test_simulated_variance_matches_analytic_expectation() -> None:
    """Seeded MC check; tolerances justified in methodology section 10.

    n=4000: under the null, SE(mean)=0.00501 (0.02 tolerance is 3.99 SE) and
    SE(sample variance)=0.00144 (12% relative tolerance is 8.34 SE).
    """
    config = WrightFisherConfig.haploid(20)
    m = config.allele_copy_count
    initial = 10
    generations = 10
    replicates = 4000
    rng = make_rng(2024, "wright_fisher", "variance_check")
    finals = np.array(
        [
            simulate_drift(config, initial, generations, rng)[-1]
            for _ in range(replicates)
        ]
    )
    empirical_variance = float(np.var(finals / m, ddof=1))
    empirical_mean = float(finals.mean() / m)
    assert empirical_mean == pytest.approx(initial / m, abs=0.02)
    assert empirical_variance == pytest.approx(
        variance_after_generations(config, initial, generations), rel=0.12
    )


def test_simulated_fixation_fraction_matches_initial_frequency() -> None:
    """Seeded MC check; tolerance justified in methodology section 10.

    n=2000: under the null, SE(proportion)=0.01025 (0.05 tolerance is 4.88 SE).
    """
    config = WrightFisherConfig.haploid(10)
    m = config.allele_copy_count
    initial = 3
    replicates = 2000
    rng = make_rng(99, "wright_fisher", "fixation_check")
    finals = np.array(
        [simulate_drift(config, initial, 200, rng)[-1] for _ in range(replicates)]
    )
    assert float(np.mean(finals == m)) == pytest.approx(initial / m, abs=0.05)


def test_reproducibility_is_independent_of_timestamp_metadata() -> None:
    config = WrightFisherConfig.haploid(12)
    common = {
        "provenance": Provenance.synthetic,
        "seed": 99,
        "model_version": "wright_fisher-0.1",
        "code_version": "test",
        "config": {"population_size": 12, "ploidy": 1},
    }
    early = RunMetadata(created_at=datetime(2020, 1, 1, tzinfo=UTC), **common)
    late = RunMetadata(created_at=datetime(2026, 1, 1, tzinfo=UTC), **common)

    assert early.created_at != late.created_at
    np.testing.assert_array_equal(
        simulate_drift_seeded(config, 5, 40, seed=early.seed),
        simulate_drift_seeded(config, 5, 40, seed=late.seed),
    )
