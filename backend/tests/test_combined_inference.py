from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from evoprobe.adaptive_sampling.combined_eig import combined_expected_information_gain
from evoprobe.inference.combined import (
    CombinedParameterization,
    combined_candidate_prior,
    combined_log_likelihood,
    combined_mechanism_prior,
    combined_model_evidence,
    combined_parameter_grid,
    combined_posterior_from_log_evidence,
)
from evoprobe.inference.hmm import (
    Observation,
    ObservationSeries,
    forward_filter,
    forward_filter_from_distribution,
)
from evoprobe.simulation.combined import CombinedConfig, combined_transition_matrix
from evoprobe.simulation.initial_state import (
    initial_state_from_observation,
    point_mass_initial_state,
)
from evoprobe.simulation.migration import MigrationConfig, migration_transition_matrix
from evoprobe.simulation.mutation import MutationConfig, mutation_transition_matrix
from evoprobe.simulation.selection import SelectionConfig, selection_transition_matrix
from evoprobe.simulation.wright_fisher import WrightFisherConfig, transition_matrix


def _series() -> ObservationSeries:
    return ObservationSeries(
        initial_copies=3,
        observations=(
            Observation(generation=5, focal_count=3, sample_size=8),
            Observation(generation=10, focal_count=5, sample_size=8),
            Observation(generation=15, focal_count=6, sample_size=8),
        ),
    )


def test_combined_parameter_grid_is_unique_and_contains_neutral_model() -> None:
    grid = combined_parameter_grid()
    neutral = CombinedParameterization()
    assert len(grid) == len(set(grid)) == 125
    assert neutral in grid
    assert all(item.source_frequency == 0.0 for item in grid if item.migration_rate == 0.0)


def test_mechanism_prior_balances_activation_probabilities() -> None:
    grid = combined_parameter_grid()
    prior = combined_mechanism_prior(grid=grid, activation_probability=0.5)
    assert set(prior) == set(grid)
    assert sum(prior.values()) == pytest.approx(1.0, rel=1e-12)
    for process, is_active in (
        ("mutation", lambda item: item.mutation_active),
        ("migration", lambda item: item.migration_active),
        ("selection", lambda item: item.selection_active),
    ):
        mass = sum(weight for item, weight in prior.items() if is_active(item))
        assert mass == pytest.approx(0.5, rel=1e-12), process


@pytest.mark.parametrize("probability", [0.0, 1.0, -0.1, 1.1])
def test_mechanism_prior_rejects_invalid_activation_probability(
    probability: float,
) -> None:
    with pytest.raises(ValueError, match="activation_probability"):
        combined_mechanism_prior(activation_probability=probability)


@pytest.mark.parametrize(
    ("parameterization", "standalone_matrix"),
    [
        (
            CombinedParameterization(),
            lambda baseline: transition_matrix(baseline),
        ),
        (
            CombinedParameterization(selection_coefficient=0.03),
            lambda baseline: selection_transition_matrix(SelectionConfig(baseline, 0.03)),
        ),
        (
            CombinedParameterization(
                forward_mutation_rate=0.02,
                backward_mutation_rate=0.01,
            ),
            lambda baseline: mutation_transition_matrix(MutationConfig(baseline, 0.02, 0.01)),
        ),
        (
            CombinedParameterization(migration_rate=0.1, source_frequency=0.8),
            lambda baseline: migration_transition_matrix(MigrationConfig(baseline, 0.1, 0.8)),
        ),
    ],
)
def test_combined_log_likelihood_matches_standalone_filter(
    parameterization: CombinedParameterization,
    standalone_matrix: Callable[[WrightFisherConfig], np.ndarray],
) -> None:
    baseline = WrightFisherConfig.haploid(10)
    series = _series()
    initial = point_mass_initial_state(10, series.initial_copies)
    matrix = standalone_matrix(baseline)
    expected = forward_filter(matrix, series, series.initial_copies, 10).log_likelihood
    actual = combined_log_likelihood(baseline, series, initial, parameterization)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_forward_filter_from_distribution_matches_point_mass() -> None:
    baseline = WrightFisherConfig.haploid(10)
    series = _series()
    point = point_mass_initial_state(10, series.initial_copies)
    from_point = forward_filter_from_distribution(
        transition_matrix(baseline), series, point, 10
    )
    from_legacy = forward_filter(
        transition_matrix(baseline), series, series.initial_copies, 10
    )
    assert from_point.log_likelihood == pytest.approx(from_legacy.log_likelihood)
    assert np.allclose(from_point.state_probabilities, from_legacy.state_probabilities)


def test_later_analysis_window_start_uses_initial_generation() -> None:
    baseline = WrightFisherConfig.haploid(10)
    matrix = combined_transition_matrix(CombinedConfig(baseline, selection_coefficient=0.03))
    early = ObservationSeries(
        initial_copies=3,
        observations=(Observation(generation=10, focal_count=4, sample_size=8),),
    )
    late = ObservationSeries(
        initial_copies=3,
        observations=(Observation(generation=20, focal_count=4, sample_size=8),),
    )
    initial = point_mass_initial_state(10, 3)
    early_result = forward_filter_from_distribution(
        matrix, early, initial, 10, initial_generation=0
    )
    late_result = forward_filter_from_distribution(
        matrix, late, initial, 10, initial_generation=10
    )
    assert late_result.log_likelihood == pytest.approx(early_result.log_likelihood)
    assert np.allclose(late_result.state_probabilities, early_result.state_probabilities)


def test_combined_posterior_is_normalized_and_reports_mechanism_probabilities() -> None:
    baseline = WrightFisherConfig.haploid(20)
    series = ObservationSeries(
        initial_copies=4,
        observations=(
            Observation(generation=5, focal_count=6, sample_size=12),
            Observation(generation=10, focal_count=9, sample_size=12),
            Observation(generation=15, focal_count=11, sample_size=12),
        ),
    )
    initial = initial_state_from_observation(4, 12, 20)
    result = combined_model_evidence(baseline, series, initial)

    assert math.isclose(sum(result.posterior.values()), 1.0, rel_tol=1e-12)
    assert set(result.posterior) == set(result.parameterizations)
    assert all(0.0 <= value <= 1.0 for value in result.mechanism_probabilities.values())
    assert 0.0 <= result.all_off_posterior <= 1.0
    assert result.effective_parameterizations == pytest.approx(
        math.exp(result.posterior_entropy)
    )
    assert result.max_posterior == pytest.approx(max(result.posterior.values()))


def test_single_parameterization_posterior_and_eig_are_degenerate() -> None:
    baseline = WrightFisherConfig.haploid(6)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=3, focal_count=2, sample_size=5),),
    )
    initial = point_mass_initial_state(6, 2)
    neutral = CombinedParameterization()
    result = combined_model_evidence(
        baseline,
        series,
        initial,
        grid=(neutral,),
    )
    assert result.posterior == {neutral: pytest.approx(1.0)}
    assert result.mechanism_probabilities == {
        "mutation": 0.0,
        "migration": 0.0,
        "selection": 0.0,
    }
    assert result.all_off_posterior == pytest.approx(1.0)

    eig = combined_expected_information_gain(
        baseline,
        series,
        initial,
        result,
        (5, 6),
        5,
    )
    assert eig.units == "nats"
    for candidate in eig.candidates:
        assert candidate.eig == pytest.approx(0.0, abs=1e-15)
        assert len(candidate.predictive_probabilities) == 6
        assert math.isclose(sum(candidate.predictive_probabilities), 1.0, rel_tol=1e-12)


def test_combined_eig_matches_direct_enumeration() -> None:
    baseline = WrightFisherConfig.haploid(6)
    series = ObservationSeries(
        initial_copies=2,
        observations=(
            Observation(generation=3, focal_count=2, sample_size=5),
            Observation(generation=5, focal_count=3, sample_size=5),
        ),
    )
    initial = point_mass_initial_state(6, 2)
    grid = (
        CombinedParameterization(),
        CombinedParameterization(selection_coefficient=0.03),
        CombinedParameterization(forward_mutation_rate=0.01, backward_mutation_rate=0.01),
        CombinedParameterization(selection_coefficient=0.03, forward_mutation_rate=0.01),
    )
    result = combined_model_evidence(baseline, series, initial, grid=grid)
    eig = combined_expected_information_gain(
        baseline,
        series,
        initial,
        result,
        (7, 8),
        5,
    )
    prior_entropy = -sum(
        weight * math.log(weight) for weight in result.posterior.values() if weight > 0.0
    )
    for candidate in eig.candidates:
        direct = 0.0
        for count, observation_probability in enumerate(candidate.predictive_probabilities):
            joint = {
                parameterization: result.posterior[parameterization]
                * candidate.parameterization_predictive_probabilities[parameterization][count]
                for parameterization in result.parameterizations
            }
            total = sum(joint.values())
            posterior_after = [weight / total for weight in joint.values()]
            posterior_entropy = -sum(
                weight * math.log(weight) for weight in posterior_after if weight > 0.0
            )
            direct += observation_probability * (prior_entropy - posterior_entropy)
        assert candidate.eig == pytest.approx(direct, rel=1e-11, abs=1e-15)


def test_combined_marginals_normalize_and_reject_unknown_parameter() -> None:
    baseline = WrightFisherConfig.haploid(6)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=3, focal_count=2, sample_size=5),),
    )
    initial = point_mass_initial_state(6, 2)
    result = combined_model_evidence(
        baseline,
        series,
        initial,
        grid=(
            CombinedParameterization(),
            CombinedParameterization(selection_coefficient=0.03),
            CombinedParameterization(selection_coefficient=-0.03),
        ),
    )
    marginal = result.marginal("selection_coefficient")
    assert math.isclose(sum(marginal.values()), 1.0, rel_tol=1e-12)
    assert set(marginal) == {0.0, 0.03, -0.03}
    with pytest.raises(ValueError, match="unknown parameter"):
        result.marginal("not_a_parameter")


def test_phase1b_candidate_priors_are_normalized_and_eligible() -> None:
    grid = combined_parameter_grid()
    for candidate in ("R0", "R1", "C1", "C2", "C3", "C4"):
        prior = combined_candidate_prior(candidate, grid=grid)
        assert set(prior) == set(grid)
        assert sum(prior.values()) == pytest.approx(1.0, rel=1e-12)


def test_phase1b_candidate_prior_mechanism_masses() -> None:
    grid = combined_parameter_grid()
    expected = {
        "R0": 0.8,
        "R1": 0.5,
        "C1": 0.25,
        "C2": 0.3125,
        "C3": 0.25,
        "C4": 0.25,
    }
    for candidate, mass in expected.items():
        prior = combined_candidate_prior(candidate, grid=grid)
        for predicate in (
            lambda item: item.mutation_active,
            lambda item: item.migration_active,
            lambda item: item.selection_active,
        ):
            assert sum(
                weight for item, weight in prior.items() if predicate(item)
            ) == pytest.approx(mass, rel=1e-12)


def test_phase1b_c2_matches_truncated_poisson_pattern_probabilities() -> None:
    grid = combined_parameter_grid()
    prior = combined_candidate_prior("C2", grid=grid)
    by_pattern: dict[tuple[bool, bool, bool], float] = {}
    for item, weight in prior.items():
        signature = (
            item.mutation_active,
            item.migration_active,
            item.selection_active,
        )
        by_pattern[signature] = by_pattern.get(signature, 0.0) + weight
    for signature, pattern_mass in by_pattern.items():
        k = sum(signature)
        expected = {0: 0.375, 1: 0.125, 2: 0.0625, 3: 0.0625}[k]
        assert pattern_mass == pytest.approx(expected, rel=1e-12)


def test_phase1b_c3_matches_beta_bernoulli_pattern_probabilities() -> None:
    grid = combined_parameter_grid()
    prior = combined_candidate_prior("C3", grid=grid)
    by_pattern: dict[tuple[bool, bool, bool], float] = {}
    for item, weight in prior.items():
        signature = (
            item.mutation_active,
            item.migration_active,
            item.selection_active,
        )
        by_pattern[signature] = by_pattern.get(signature, 0.0) + weight
    for signature, pattern_mass in by_pattern.items():
        expected = {0: 0.5, 1: 0.1, 2: 0.05, 3: 0.05}[sum(signature)]
        assert pattern_mass == pytest.approx(expected, rel=1e-12)


def test_phase1b_c4_symmetrizes_mutation_direction_within_pattern() -> None:
    grid = combined_parameter_grid()
    prior = combined_candidate_prior("C4", grid=grid)
    by_pattern: dict[tuple[bool, bool, bool], list[tuple[CombinedParameterization, float]]] = {}
    for item, weight in prior.items():
        signature = (
            item.mutation_active,
            item.migration_active,
            item.selection_active,
        )
        by_pattern.setdefault(signature, []).append((item, weight))
    for signature, members in by_pattern.items():
        if not signature[0]:
            continue
        pattern_mass = sum(weight for _, weight in members)
        direction_mass = {"both": 0.0, "forward": 0.0, "backward": 0.0}
        for item, weight in members:
            forward = item.forward_mutation_rate > 0.0
            backward = item.backward_mutation_rate > 0.0
            key = (
                "both"
                if forward and backward
                else "forward"
                if forward
                else "backward"
            )
            direction_mass[key] += weight
        for mass in direction_mass.values():
            assert mass == pytest.approx(pattern_mass / 3.0, rel=1e-12)


def test_combined_posterior_from_log_evidence_matches_model_evidence() -> None:
    baseline = WrightFisherConfig.haploid(12)
    series = _series()
    initial = point_mass_initial_state(baseline.allele_copy_count, 3)
    grid = combined_parameter_grid()
    prior = combined_candidate_prior("C3", grid=grid)
    direct = combined_model_evidence(
        baseline, series, initial, grid=grid, prior=prior
    )
    log_evidence = {
        parameterization: combined_log_likelihood(
            baseline, series, initial, parameterization
        )
        for parameterization in grid
    }
    reused = combined_posterior_from_log_evidence(
        grid, log_evidence, prior, direct.initial_state
    )
    assert reused.log_evidence == direct.log_evidence
    assert reused.posterior == pytest.approx(direct.posterior)
    assert reused.mechanism_probabilities == pytest.approx(
        direct.mechanism_probabilities
    )
