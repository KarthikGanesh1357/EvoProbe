from __future__ import annotations

import math

import pytest

from evoprobe.adaptive_sampling.eig import expected_information_gain
from evoprobe.demo import (
    DemoConfig,
    generate_synthetic_data,
    run_demo_analysis,
)
from evoprobe.inference.hmm import CANDIDATE_MODELS, ObservationSeries
from evoprobe.simulation.wright_fisher import WrightFisherConfig


def test_synthetic_generation_is_reproducible_and_seeded() -> None:
    config = DemoConfig(generating_hypothesis="mutation", seed=7)
    first = generate_synthetic_data(config)
    second = generate_synthetic_data(config)
    assert first == second
    different = generate_synthetic_data(
        DemoConfig(generating_hypothesis="mutation", seed=8)
    )
    assert (
        first.latent_trajectory != different.latent_trajectory
        or first.observations != different.observations
    )


def test_observations_are_bounded_by_sample_size_and_separate_from_latent_state() -> None:
    config = DemoConfig(
        generating_hypothesis="migration",
        sample_size=11,
        observation_generations=(2, 4, 6),
    )
    data = generate_synthetic_data(config)
    assert len(data.observations) == 3
    for observation in data.observations:
        assert 0 <= observation.focal_count <= observation.sample_size
        assert observation.sample_size == 11


def test_demo_analysis_is_reproducible_for_scientific_outputs() -> None:
    config = DemoConfig(generating_hypothesis="selection", seed=12)
    first = run_demo_analysis(config)
    second = run_demo_analysis(config)
    assert first.latent_trajectory == second.latent_trajectory
    assert first.observations == second.observations
    assert first.comparison.posterior == second.comparison.posterior
    assert first.comparison.log_evidence == second.comparison.log_evidence
    assert first.eig.candidates == second.eig.candidates
    assert first.eig.recommended_generation == second.eig.recommended_generation


def test_inference_does_not_privilege_the_generating_configuration() -> None:
    selection = DemoConfig(generating_hypothesis="selection", seed=4)
    mutation = DemoConfig(generating_hypothesis="mutation", seed=4)
    selection_data = generate_synthetic_data(selection)
    mutation_data = generate_synthetic_data(mutation)
    assert selection_data.observations != mutation_data.observations
    baseline = WrightFisherConfig.haploid(selection.population_size)
    comparison = run_demo_analysis(selection).comparison
    assert set(comparison.posterior) == set(CANDIDATE_MODELS)
    assert math.isclose(
        sum(comparison.posterior.values()),
        1.0,
        rel_tol=1e-12,
    )
    assert baseline.allele_copy_count == selection.population_size


def test_invalid_population_size_rejected() -> None:
    with pytest.raises(ValueError, match="population_size"):
        DemoConfig(population_size=101)


def test_invalid_observation_schedule_rejected() -> None:
    with pytest.raises(ValueError, match="at most 25"):
        DemoConfig(observation_generations=tuple(range(26)))


def test_candidates_must_follow_final_observation() -> None:
    with pytest.raises(ValueError, match="strictly after the final observation"):
        DemoConfig(
            observation_generations=(10, 20),
            candidate_generations=(20, 21),
        )


def test_sample_size_cannot_exceed_population() -> None:
    with pytest.raises(ValueError, match="sample_size"):
        DemoConfig(population_size=10, sample_size=11)


def test_eig_core_rejects_non_future_candidate_before_demo_validation() -> None:
    config = DemoConfig(observation_generations=(5, 10), candidate_generations=(11, 12))
    data = generate_synthetic_data(config)
    baseline = WrightFisherConfig.haploid(config.population_size)
    series = ObservationSeries(config.initial_copies, data.observations)
    comparison = run_demo_analysis(config).comparison
    with pytest.raises(ValueError, match="after the final observation"):
        expected_information_gain(
            baseline,
            series,
            comparison.posterior,
            (10, 11),
            10,
        )
