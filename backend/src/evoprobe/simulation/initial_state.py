"""Initial-state distributions for analysis-window starting points.

Standing variation is represented here as an initial-state condition. It is not a
transition operator and must not be interpreted as a within-window process.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.validation import require_finite_real, require_integer


@dataclass(frozen=True, slots=True)
class InitialStateSummary:
    """Descriptive summaries of an initial-state distribution."""

    mean_frequency: float
    variance: float
    boundary_probability: float
    polymorphism_probability: float


def _validate_state_probabilities(
    probabilities: object,
    m: int,
) -> NDArray[np.float64]:
    array = np.asarray(probabilities, dtype=np.float64)
    if array.shape != (m + 1,):
        raise ValueError(f"initial-state probabilities must have shape ({m + 1},)")
    if not np.all(np.isfinite(array)):
        raise ValueError("initial-state probabilities must be finite")
    if np.any(array < 0.0):
        raise ValueError("initial-state probabilities must be non-negative")
    total = float(array.sum())
    if total <= 0.0:
        raise ValueError("initial-state probabilities must have positive sum")
    return array / total


def point_mass_initial_state(m: int, copies: int) -> NDArray[np.float64]:
    """Return a point-mass initial state at ``copies``."""
    m = require_integer(m, "m")
    if m <= 0:
        raise ValueError("m must be positive")
    copies = require_integer(copies, "copies")
    if copies < 0 or copies > m:
        raise ValueError("copies must be between 0 and m")
    probabilities = np.zeros(m + 1, dtype=np.float64)
    probabilities[copies] = 1.0
    return probabilities


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def beta_binomial_initial_state(
    m: int,
    alpha: float,
    beta: float,
) -> NDArray[np.float64]:
    """Discretized Beta-Binomial distribution over latent initial copy counts.

    The latent initial frequency is ``p ~ Beta(alpha, beta)`` and the initial population
    state is ``X ~ Binomial(m, p)``, marginalized over ``p``.
    """
    m = require_integer(m, "m")
    if m <= 0:
        raise ValueError("m must be positive")
    alpha = require_finite_real(alpha, "alpha")
    beta = require_finite_real(beta, "beta")
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha and beta must be positive")
    log_terms = np.empty(m + 1, dtype=np.float64)
    log_beta_prior = _log_beta(alpha, beta)
    for copies in range(m + 1):
        log_terms[copies] = (
            math.lgamma(m + 1)
            - math.lgamma(copies + 1)
            - math.lgamma(m - copies + 1)
            + _log_beta(copies + alpha, m - copies + beta)
            - log_beta_prior
        )
    maximum = float(np.max(log_terms))
    probabilities = np.exp(log_terms - maximum)
    return probabilities / probabilities.sum()


def initial_state_from_observation(
    focal_count: int,
    sample_size: int,
    m: int,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> NDArray[np.float64]:
    """Initial-state prior after observing a baseline binomial sample.

    A uniform ``Beta(alpha, beta)`` prior on the latent initial frequency is updated with
    ``focal_count`` successes out of ``sample_size`` draws. The returned distribution is the
    Beta-Binomial predictive law for the latent population copy count, preserving initial
    observation uncertainty.
    """
    focal_count = require_integer(focal_count, "focal_count")
    sample_size = require_integer(sample_size, "sample_size")
    m = require_integer(m, "m")
    if m <= 0:
        raise ValueError("m must be positive")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if focal_count < 0 or focal_count > sample_size:
        raise ValueError("focal_count must be between 0 and sample_size")
    posterior_alpha = require_finite_real(alpha, "alpha") + focal_count
    posterior_beta = require_finite_real(beta, "beta") + sample_size - focal_count
    return beta_binomial_initial_state(m, posterior_alpha, posterior_beta)


def initial_state_summary(probabilities: Any, m: int) -> InitialStateSummary:
    """Summarize mean, variance, boundary mass and polymorphism probability."""
    m = require_integer(m, "m")
    if m <= 0:
        raise ValueError("m must be positive")
    normalized = _validate_state_probabilities(probabilities, m)
    states = np.arange(m + 1, dtype=np.float64) / m
    mean = float(normalized @ states)
    variance = float(normalized @ (states**2)) - mean**2
    boundary = float(normalized[0] + normalized[m])
    return InitialStateSummary(
        mean_frequency=mean,
        variance=max(0.0, variance),
        boundary_probability=boundary,
        polymorphism_probability=max(0.0, 1.0 - boundary),
    )


def sample_initial_copies(
    probabilities: Any,
    m: int,
    rng: np.random.Generator,
) -> int:
    """Draw one latent initial copy count from a validated state distribution."""
    m = require_integer(m, "m")
    if m <= 0:
        raise ValueError("m must be positive")
    normalized = _validate_state_probabilities(probabilities, m)
    return int(rng.choice(m + 1, p=normalized))


__all__ = [
    "InitialStateSummary",
    "beta_binomial_initial_state",
    "initial_state_from_observation",
    "initial_state_summary",
    "point_mass_initial_state",
    "sample_initial_copies",
]
