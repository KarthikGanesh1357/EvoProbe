"""Correctness tests for the forward filter against brute-force enumeration."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray

from evoprobe.data import Observation
from evoprobe.inference.filter import binomial_log_pmf, forward_filter, logsumexp
from evoprobe.models import Hypothesis, transition_matrix


def _brute_force_log_likelihood(
    m: int,
    observations: tuple[Observation, ...],
    initial_copies: int,
    matrix: NDArray[np.float64],
) -> float:
    total = -math.inf
    for path in itertools.product(range(m + 1), repeat=len(observations)):
        log_prob = 0.0
        previous = initial_copies
        for state, observation in zip(path, observations, strict=True):
            probability = matrix[previous, state]
            log_prob += math.log(probability) if probability > 0.0 else -math.inf
            log_prob += binomial_log_pmf(
                observation.focal_count, observation.sample_size, state / m
            )
            previous = state
        total = float(np.logaddexp(total, log_prob))
    return total


def test_filter_matches_brute_force_enumeration() -> None:
    m = 3
    matrix = transition_matrix(m, Hypothesis.drift, ())
    observations = (
        Observation(generation=1, focal_count=1, sample_size=2),
        Observation(generation=2, focal_count=2, sample_size=3),
    )
    result = forward_filter(matrix, observations, initial_copies=1)
    expected = _brute_force_log_likelihood(m, observations, 1, matrix)
    assert math.isclose(result.log_likelihood, expected, rel_tol=1e-12)
    assert math.isclose(float(result.state_probabilities.sum()), 1.0)


def test_filter_reports_impossible_data() -> None:
    m = 4
    matrix = transition_matrix(m, Hypothesis.drift, ())
    observation = Observation(generation=1, focal_count=2, sample_size=4)
    result = forward_filter(matrix, (observation,), initial_copies=0)
    assert result.log_likelihood == -math.inf
    assert np.all(result.state_probabilities == 0.0)


def test_filter_allows_observation_at_initial_generation() -> None:
    m = 5
    matrix = transition_matrix(m, Hypothesis.drift, ())
    observation = Observation(generation=3, focal_count=3, sample_size=5)
    result = forward_filter(matrix, (observation,), initial_copies=3, initial_generation=3)
    assert math.isfinite(result.log_likelihood)


def test_filter_rejects_unordered_observations() -> None:
    matrix = transition_matrix(3, Hypothesis.drift, ())
    observation = Observation(generation=2, focal_count=1, sample_size=2)
    with pytest.raises(ValueError, match="strictly increasing"):
        forward_filter(matrix, (observation, observation), 1)


def test_filter_rejects_observation_before_initial_generation() -> None:
    matrix = transition_matrix(3, Hypothesis.drift, ())
    observation = Observation(generation=1, focal_count=1, sample_size=2)
    with pytest.raises(ValueError, match="precede"):
        forward_filter(matrix, (observation,), 1, initial_generation=5)


def test_filter_rejects_invalid_initial_copies() -> None:
    matrix = transition_matrix(3, Hypothesis.drift, ())
    observation = Observation(generation=1, focal_count=1, sample_size=2)
    with pytest.raises(ValueError, match="between 0 and M"):
        forward_filter(matrix, (observation,), initial_copies=4)


def test_filter_is_deterministic() -> None:
    matrix = transition_matrix(6, Hypothesis.selection, (0.03,))
    observations = (
        Observation(generation=2, focal_count=1, sample_size=4),
        Observation(generation=5, focal_count=3, sample_size=4),
    )
    first = forward_filter(matrix, observations, 2)
    second = forward_filter(matrix, observations, 2)
    assert first.log_likelihood == second.log_likelihood
    np.testing.assert_array_equal(first.state_probabilities, second.state_probabilities)


def test_binomial_log_pmf_boundaries() -> None:
    assert binomial_log_pmf(0, 5, 0.0) == 0.0
    assert binomial_log_pmf(1, 5, 0.0) == -math.inf
    assert binomial_log_pmf(5, 5, 1.0) == 0.0
    assert binomial_log_pmf(4, 5, 1.0) == -math.inf


def test_logsumexp_matches_naive_sum() -> None:
    values = [-1.0, 2.0, -3.0]
    expected = math.log(sum(math.exp(value) for value in values))
    assert math.isclose(logsumexp(values), expected)
    assert logsumexp([-math.inf, -math.inf]) == -math.inf
