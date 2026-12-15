"""Numerically stable forward filtering for the finite-state HMM.

The latent state is the focal allele-copy count in ``0..M``; the emission is
``Y_t | X_t ~ Binomial(n_t, X_t / M)``. Likelihoods are accumulated in log space and the
state distribution is renormalized after every observation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.data import Observation


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Outcome of the scaled forward filter at the final observation."""

    log_likelihood: float
    state_probabilities: NDArray[np.float64]
    last_generation: int


def binomial_log_pmf(k: int, n: int, p: float) -> float:
    """Binomial log mass, stable at the boundaries ``p = 0`` and ``p = 1``."""
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def logsumexp(values: Sequence[float] | NDArray[np.float64]) -> float:
    """Stable log-sum-exp over a non-empty sequence or array."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("values must not be empty")
    maximum = float(np.max(array))
    if maximum == -math.inf:
        return -math.inf
    return maximum + math.log(float(np.exp(array - maximum).sum()))


def emission_log_probabilities(observation: Observation, m: int) -> NDArray[np.float64]:
    """Log emission probabilities for every latent state ``0..M``."""
    return np.array(
        [
            binomial_log_pmf(observation.focal_count, observation.sample_size, i / m)
            for i in range(m + 1)
        ],
        dtype=np.float64,
    )


def forward_filter(
    transition: NDArray[np.float64],
    observations: Sequence[Observation],
    initial_copies: int,
    *,
    initial_generation: int = 0,
    power_cache: dict[int, NDArray[np.float64]] | None = None,
) -> FilterResult:
    """Run the scaled forward filter from a point-mass initial state.

    The initial state is the latent state at ``initial_generation``; each observation is
    reached by propagating ``generation - previous_generation`` steps through
    ``transition``. Returns the marginal log likelihood and the filtered state
    distribution at the final observation.

    ``power_cache`` may hold precomputed ``transition ** gap`` matrices; it is only valid
    for a fixed ``transition`` and is shared across replicate groups for speed.
    """
    if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
        raise ValueError("transition must be a square matrix")
    m = transition.shape[0] - 1
    if initial_copies < 0 or initial_copies > m:
        raise ValueError("initial_copies must be between 0 and M")
    if initial_generation < 0:
        raise ValueError("initial_generation must be non-negative")
    if not observations:
        raise ValueError("at least one observation is required")

    alpha = np.zeros(m + 1, dtype=np.float64)
    alpha[initial_copies] = 1.0
    log_likelihood = 0.0
    previous_generation = initial_generation
    last_observation_generation = -1
    for observation in observations:
        if observation.generation <= last_observation_generation:
            raise ValueError("observation generations must be strictly increasing")
        if observation.generation < previous_generation:
            raise ValueError("observations must not precede the initial generation")
        last_observation_generation = observation.generation
        gap = observation.generation - previous_generation
        if gap > 0:
            if power_cache is None:
                step = np.linalg.matrix_power(transition, gap)
            else:
                cached = power_cache.get(gap)
                if cached is None:
                    cached = np.linalg.matrix_power(transition, gap)
                    power_cache[gap] = cached
                step = cached
            alpha = alpha @ step
        emission = emission_log_probabilities(observation, m)
        emission_max = float(np.max(emission))
        if emission_max == -math.inf:
            return FilterResult(-math.inf, np.zeros(m + 1), observation.generation)
        alpha = alpha * np.exp(emission - emission_max)
        total = float(alpha.sum())
        if total <= 0.0:
            return FilterResult(-math.inf, np.zeros(m + 1), observation.generation)
        log_likelihood += math.log(total) + emission_max
        alpha /= total
        previous_generation = observation.generation
    return FilterResult(log_likelihood, alpha, previous_generation)
