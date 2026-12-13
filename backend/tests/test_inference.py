from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from evoprobe.adaptive_sampling.eig import expected_information_gain
from evoprobe.inference.hmm import (
    CANDIDATE_MODELS,
    DEFAULT_SELECTION_GRID,
    Hypothesis,
    Observation,
    ObservationSeries,
    binomial_log_pmf,
    compare_models,
    forward_filter,
    log_evidence_selection,
    logsumexp,
)
from evoprobe.simulation.selection import SelectionConfig, selection_transition_matrix
from evoprobe.simulation.wright_fisher import WrightFisherConfig, transition_matrix


def _brute_force_likelihood(
    matrix: np.ndarray,
    series: ObservationSeries,
    m: int,
) -> float:
    total = 0.0
    states = range(m + 1)
    for path in itertools.product(states, repeat=len(series.observations)):
        probability = 1.0
        previous_state = series.initial_copies
        previous_generation = 0
        for state, observation in zip(path, series.observations, strict=True):
            gap = observation.generation - previous_generation
            power = np.linalg.matrix_power(matrix, gap)
            probability *= float(power[previous_state, state])
            probability *= math.exp(
                binomial_log_pmf(
                    observation.focal_count,
                    observation.sample_size,
                    state / m,
                )
            )
            previous_state = state
            previous_generation = observation.generation
        total += probability
    return total


def test_hmm_likelihood_matches_brute_force_enumeration() -> None:
    config = WrightFisherConfig.haploid(4)
    series = ObservationSeries(
        initial_copies=1,
        observations=(
            Observation(generation=1, focal_count=2, sample_size=3),
            Observation(generation=3, focal_count=3, sample_size=3),
        ),
    )
    result = forward_filter(transition_matrix(config), series, 1, 4)
    brute_force = _brute_force_likelihood(transition_matrix(config), series, 4)
    assert math.isclose(math.exp(result.log_likelihood), brute_force, rel_tol=1e-12)
    assert math.isclose(float(result.state_probabilities.sum()), 1.0, rel_tol=1e-12)


def test_selection_marginal_evidence_matches_direct_grid_enumeration() -> None:
    config = WrightFisherConfig.haploid(5)
    series = ObservationSeries(
        initial_copies=2,
        observations=(
            Observation(generation=1, focal_count=2, sample_size=4),
            Observation(generation=2, focal_count=3, sample_size=4),
        ),
    )
    direct_terms = []
    for coefficient in DEFAULT_SELECTION_GRID:
        selection_matrix = selection_transition_matrix(
            SelectionConfig(config, coefficient)
        )
        filtered = forward_filter(selection_matrix, series, series.initial_copies, 5)
        direct_terms.append(-math.log(len(DEFAULT_SELECTION_GRID)) + filtered.log_likelihood)
    assert math.isclose(
        log_evidence_selection(config, series),
        logsumexp(direct_terms),
        rel_tol=1e-12,
    )


def test_compare_models_normalizes_posteriors_and_returns_all_hypotheses() -> None:
    config = WrightFisherConfig.haploid(8)
    series = ObservationSeries(
        initial_copies=3,
        observations=(
            Observation(generation=1, focal_count=2, sample_size=5),
            Observation(generation=3, focal_count=4, sample_size=5),
        ),
    )
    result = compare_models(config, series)
    assert set(result.posterior) == set(CANDIDATE_MODELS)
    assert set(result.log_evidence) == set(CANDIDATE_MODELS)
    assert math.isclose(sum(result.posterior.values()), 1.0, rel_tol=1e-12)
    assert all(value >= 0.0 for value in result.posterior.values())
    assert all(math.isfinite(value) for value in result.log_evidence.values())


def test_equal_family_prior_is_used_by_default() -> None:
    config = WrightFisherConfig.haploid(6)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=1, focal_count=2, sample_size=3),),
    )
    result = compare_models(config, series)
    assert math.isclose(sum(result.posterior.values()), 1.0, rel_tol=1e-12)
    log_joint = {
        hypothesis: math.log(0.25) + value
        for hypothesis, value in result.log_evidence.items()
    }
    marginal = logsumexp(list(log_joint.values()))
    expected = {
        hypothesis: math.exp(value - marginal) for hypothesis, value in log_joint.items()
    }
    for hypothesis in CANDIDATE_MODELS:
        assert math.isclose(
            result.posterior[hypothesis], expected[hypothesis], rel_tol=1e-12
        )


def test_eig_rejects_candidate_at_or_before_last_observation() -> None:
    config = WrightFisherConfig.haploid(5)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=3, focal_count=2, sample_size=4),),
    )
    posterior = compare_models(config, series).posterior
    with pytest.raises(ValueError, match="after the final observation"):
        expected_information_gain(config, series, posterior, (3,), 4)


def test_eig_rejects_future_sample_larger_than_population() -> None:
    config = WrightFisherConfig.haploid(5)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=1, focal_count=2, sample_size=4),),
    )
    posterior = compare_models(config, series).posterior
    with pytest.raises(ValueError, match="future_sample_size"):
        expected_information_gain(config, series, posterior, (2,), 6)


def test_eig_predictive_distributions_sum_to_one() -> None:
    config = WrightFisherConfig.haploid(5)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=1, focal_count=2, sample_size=4),),
    )
    posterior = compare_models(config, series).posterior
    result = expected_information_gain(config, series, posterior, (2, 3), 4)
    for candidate in result.candidates:
        assert math.isclose(
            sum(candidate.predictive_probabilities), 1.0, rel_tol=1e-12
        )
        for hypothesis in CANDIDATE_MODELS:
            assert math.isclose(
                sum(candidate.family_predictive_probabilities[hypothesis]),
                1.0,
                rel_tol=1e-12,
            )


def test_eig_matches_direct_enumeration_from_predictive_distributions() -> None:
    config = WrightFisherConfig.haploid(6)
    series = ObservationSeries(
        initial_copies=2,
        observations=(
            Observation(generation=1, focal_count=2, sample_size=4),
            Observation(generation=2, focal_count=3, sample_size=4),
        ),
    )
    posterior = compare_models(config, series).posterior
    result = expected_information_gain(config, series, posterior, (3, 4), 4)
    prior_entropy = -sum(
        value * math.log(value) for value in posterior.values() if value > 0.0
    )
    for candidate in result.candidates:
        direct = 0.0
        for focal_count, predictive_probability in enumerate(
            candidate.predictive_probabilities
        ):
            joint = {
                hypothesis: posterior[hypothesis]
                * candidate.family_predictive_probabilities[hypothesis][focal_count]
                for hypothesis in CANDIDATE_MODELS
            }
            total = sum(joint.values())
            if total <= 0.0:
                continue
            posterior_after = [value / total for value in joint.values()]
            posterior_entropy = -sum(
                value * math.log(value) for value in posterior_after if value > 0.0
            )
            direct += predictive_probability * (prior_entropy - posterior_entropy)
        assert math.isclose(candidate.eig, direct, rel_tol=1e-11, abs_tol=1e-15)


def test_uniform_posterior_is_a_fixed_point_for_tie_flags_when_all_candidates_equal() -> None:
    config = WrightFisherConfig.haploid(4)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=1, focal_count=2, sample_size=4),),
    )
    posterior = {hypothesis: 0.25 for hypothesis in CANDIDATE_MODELS}
    result = expected_information_gain(config, series, posterior, (2, 2 + 1), 4)
    assert result.recommended_generation in {2, 3}
    assert all(
        candidate.eig >= -1e-15 for candidate in result.candidates
    )


def test_invalid_model_prior_rejected_by_compare_models() -> None:
    config = WrightFisherConfig.haploid(5)
    series = ObservationSeries(
        initial_copies=2,
        observations=(Observation(generation=1, focal_count=2, sample_size=4),),
    )
    with pytest.raises(ValueError, match="exactly the four"):
        compare_models(
            config,
            series,
            model_prior={
                Hypothesis.drift: 1.0,
                Hypothesis.selection: 0.0,
                Hypothesis.mutation: 0.0,
            },
        )
