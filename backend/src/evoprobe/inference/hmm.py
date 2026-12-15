"""Finite-state HMM inference for the four standalone haploid Wright-Fisher hypotheses.

The latent state is the number of focal allele copies ``X_t`` in a haploid population of
known size ``M``. Observations are binomial samples ``Y_t | X_t ~ Binomial(n_t, X_t/M)``;
observed sample counts are deliberately not treated as true population counts.

Model comparison uses small, fixed, explicitly documented parameter grids. These grids and
prior weights are part of the scientific contract and must not be chosen from observed
outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.simulation.migration import MigrationConfig, migration_transition_matrix
from evoprobe.simulation.mutation import MutationConfig, mutation_transition_matrix
from evoprobe.simulation.selection import SelectionConfig, selection_transition_matrix
from evoprobe.simulation.wright_fisher import WrightFisherConfig, transition_matrix


class Hypothesis(StrEnum):
    """Standalone model families compared in this MVP."""

    drift = "drift"
    selection = "selection"
    mutation = "mutation"
    migration = "migration"


CANDIDATE_MODELS: tuple[Hypothesis, ...] = (
    Hypothesis.drift,
    Hypothesis.selection,
    Hypothesis.mutation,
    Hypothesis.migration,
)

DEFAULT_SELECTION_GRID: tuple[float, ...] = (-0.03, -0.01, 0.01, 0.03)
DEFAULT_MUTATION_GRID: tuple[tuple[float, float], ...] = (
    (0.01, 0.01),
    (0.02, 0.02),
    (0.01, 0.0),
    (0.0, 0.01),
)
DEFAULT_MIGRATION_GRID: tuple[tuple[float, float], ...] = (
    (0.05, 0.2),
    (0.05, 0.8),
    (0.1, 0.2),
    (0.1, 0.8),
)


@dataclass(frozen=True, slots=True)
class Observation:
    """One sequenced sample: generation index, observed focal count and sample size."""

    generation: int
    focal_count: int
    sample_size: int

    def __post_init__(self) -> None:
        generation = require_integer(self.generation, "observation.generation")
        focal_count = require_integer(self.focal_count, "observation.focal_count")
        sample_size = require_integer(self.sample_size, "observation.sample_size")
        if generation < 0:
            raise ValueError("observation.generation must be non-negative")
        if sample_size <= 0:
            raise ValueError("observation.sample_size must be positive")
        if focal_count < 0 or focal_count > sample_size:
            raise ValueError("observation.focal_count must be between 0 and sample_size")
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "focal_count", focal_count)
        object.__setattr__(self, "sample_size", sample_size)


@dataclass(frozen=True, slots=True)
class ObservationSeries:
    """Ordered observations with a known initial population allele-copy count."""

    initial_copies: int
    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        initial_copies = require_integer(self.initial_copies, "initial_copies")
        if initial_copies < 0:
            raise ValueError("initial_copies must be non-negative")
        if not self.observations:
            raise ValueError("at least one observation is required")
        previous = -1
        for observation in self.observations:
            if not isinstance(observation, Observation):
                raise TypeError("observations must contain Observation instances")
            if observation.generation <= previous:
                raise ValueError("observation generations must be strictly increasing")
            previous = observation.generation
        object.__setattr__(self, "initial_copies", initial_copies)


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Result of the scaled HMM forward filter at the final observation."""

    log_likelihood: float
    state_probabilities: NDArray[np.float64]
    last_generation: int


@dataclass(frozen=True, slots=True)
class ModelComparisonResult:
    """Normalized posterior probabilities and log evidence for each model family."""

    log_evidence: dict[Hypothesis, float]
    posterior: dict[Hypothesis, float]


def binomial_log_pmf(k: int, n: int, p: float) -> float:
    """Binomial log probability mass, stable at the boundaries ``p=0`` and ``p=1``."""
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
    """Stable log-sum-exp for a non-empty sequence or array.

    Accepts either a Python sequence of floats or a 1-D NumPy array.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("values must not be empty")
    maxima = float(np.max(values))
    if np.isinf(maxima) and maxima < 0:
        return -math.inf
    shifted = values - maxima
    # Avoid overflow: if all values are -inf, return -inf
    if not np.any(np.isfinite(shifted)):
        return -math.inf
    return maxima + math.log(float(np.exp(shifted).sum()))


def forward_filter(
    matrix: NDArray[np.float64],
    series: ObservationSeries,
    initial_copies: int,
    m: int,
) -> FilterResult:
    """Run a numerically stable forward filter with a known initial latent state.

    The returned state probabilities are the posterior distribution of the latent allele
    copy count at the final observation generation, conditional on all observations.
    """
    if initial_copies < 0 or initial_copies > m:
        raise ValueError("initial_copies must be between 0 and M")
    if matrix.shape != (m + 1, m + 1):
        raise ValueError("transition matrix shape must be (M+1, M+1)")
    alpha = np.zeros(m + 1, dtype=np.float64)
    alpha[initial_copies] = 1.0
    log_likelihood = 0.0
    previous_generation = 0
    for observation in series.observations:
        gap = observation.generation - previous_generation
        if gap > 0:
            alpha = alpha @ np.linalg.matrix_power(matrix, gap)
        emission = np.array(
            [
                binomial_log_pmf(
                    observation.focal_count,
                    observation.sample_size,
                    i / m,
                )
                for i in range(m + 1)
            ],
            dtype=np.float64,
        )
        emission_max = float(np.max(emission))
        if emission_max == -math.inf:
            empty = np.zeros(m + 1, dtype=np.float64)
            return FilterResult(-math.inf, empty, observation.generation)
        alpha = alpha * np.exp(emission - emission_max)
        total = float(alpha.sum())
        if total <= 0.0:
            empty = np.zeros(m + 1, dtype=np.float64)
            return FilterResult(-math.inf, empty, observation.generation)
        log_likelihood += math.log(total) + emission_max
        alpha /= total
        previous_generation = observation.generation
    return FilterResult(log_likelihood, alpha, previous_generation)


def forward_filter_from_distribution(
    matrix: NDArray[np.float64],
    series: ObservationSeries,
    initial_probabilities: NDArray[np.float64],
    m: int,
    *,
    initial_generation: int = 0,
) -> FilterResult:
    """Run a numerically stable forward filter with an initial probability distribution.

    Unlike ``forward_filter`` which takes a point-mass ``initial_copies``, this function
    accepts a full distribution over initial allele-copy counts and propagates it through
    the transition matrix and observation model for each generation gap.

    The returned state probabilities are the posterior distribution of the latent allele
    copy count at the final observation generation, conditional on all observations.
    """
    if matrix.shape != (m + 1, m + 1):
        raise ValueError("transition matrix shape must be (M+1, M+1)")
    initial_probabilities = np.asarray(initial_probabilities, dtype=np.float64).flatten()
    if initial_probabilities.shape != (m + 1,):
        raise ValueError(
            f"initial_probabilities must have shape ({m + 1},), got {initial_probabilities.shape}"
        )
    if not np.all(np.isfinite(initial_probabilities)):
        raise ValueError("initial_probabilities must be finite")
    total = float(initial_probabilities.sum())
    if total <= 0.0:
        empty = np.zeros(m + 1, dtype=np.float64)
        last = series.observations[0].generation if series.observations else 0
        return FilterResult(-math.inf, empty, last)
    initial_probabilities /= total
    log_likelihood = 0.0
    previous_generation = initial_generation
    alpha = initial_probabilities.copy()
    for observation in series.observations:
        if observation.generation <= previous_generation:
            raise ValueError("observation generations must be strictly increasing")
        gap = observation.generation - previous_generation
        if gap > 0:
            alpha = alpha @ np.linalg.matrix_power(matrix, gap)
        emission = np.array(
            [
                binomial_log_pmf(
                    observation.focal_count,
                    observation.sample_size,
                    i / m,
                )
                for i in range(m + 1)
            ],
            dtype=np.float64,
        )
        emission_max = float(np.max(emission))
        if emission_max == -math.inf:
            empty = np.zeros(m + 1, dtype=np.float64)
            return FilterResult(-math.inf, empty, observation.generation)
        alpha = alpha * np.exp(emission - emission_max)
        total = float(alpha.sum())
        if total <= 0.0:
            empty = np.zeros(m + 1, dtype=np.float64)
            return FilterResult(-math.inf, empty, observation.generation)
        log_likelihood += math.log(total) + emission_max
        alpha /= total
        previous_generation = observation.generation
    return FilterResult(log_likelihood, alpha, previous_generation)


def log_likelihood_hmm(
    config: WrightFisherConfig,
    series: ObservationSeries,
) -> float:
    """Neutral drift HMM log likelihood for a single known configuration."""
    if not isinstance(config, WrightFisherConfig):
        raise TypeError("config must be a WrightFisherConfig")
    return forward_filter(
        transition_matrix(config),
        series,
        series.initial_copies,
        config.allele_copy_count,
    ).log_likelihood


def log_evidence_drift(config: WrightFisherConfig, series: ObservationSeries) -> float:
    """Drift has no additional parameter, so the likelihood is the evidence."""
    return log_likelihood_hmm(config, series)


def log_evidence_selection(
    config: WrightFisherConfig,
    series: ObservationSeries,
    grid: tuple[float, ...] = DEFAULT_SELECTION_GRID,
) -> float:
    if not grid:
        raise ValueError("selection grid must not be empty")
    log_weights = -math.log(len(grid))
    terms = []
    for coefficient in grid:
        selection_config = SelectionConfig(config, coefficient)
        log_likelihood = forward_filter(
            selection_transition_matrix(selection_config),
            series,
            series.initial_copies,
            config.allele_copy_count,
        ).log_likelihood
        terms.append(log_weights + log_likelihood)
    return logsumexp(terms)


def log_evidence_mutation(
    config: WrightFisherConfig,
    series: ObservationSeries,
    grid: tuple[tuple[float, float], ...] = DEFAULT_MUTATION_GRID,
) -> float:
    if not grid:
        raise ValueError("mutation grid must not be empty")
    log_weights = -math.log(len(grid))
    terms = []
    for u, v in grid:
        mutation_config = MutationConfig(config, u, v)
        log_likelihood = forward_filter(
            mutation_transition_matrix(mutation_config),
            series,
            series.initial_copies,
            config.allele_copy_count,
        ).log_likelihood
        terms.append(log_weights + log_likelihood)
    return logsumexp(terms)


def log_evidence_migration(
    config: WrightFisherConfig,
    series: ObservationSeries,
    grid: tuple[tuple[float, float], ...] = DEFAULT_MIGRATION_GRID,
) -> float:
    if not grid:
        raise ValueError("migration grid must not be empty")
    log_weights = -math.log(len(grid))
    terms = []
    for m, q in grid:
        migration_config = MigrationConfig(config, m, q)
        log_likelihood = forward_filter(
            migration_transition_matrix(migration_config),
            series,
            series.initial_copies,
            config.allele_copy_count,
        ).log_likelihood
        terms.append(log_weights + log_likelihood)
    return logsumexp(terms)


def compare_models(
    config: WrightFisherConfig,
    series: ObservationSeries,
    *,
    model_prior: dict[Hypothesis, float] | None = None,
) -> ModelComparisonResult:
    """Compare all four standalone hypotheses with equal family priors by default."""
    if not isinstance(config, WrightFisherConfig):
        raise TypeError("config must be a WrightFisherConfig")
    if config.allele_copy_count != config.population_size:
        raise ValueError("MVP inference requires a haploid config")
    initial = series.initial_copies
    if initial > config.allele_copy_count:
        raise ValueError("initial_copies must be between 0 and M")
    priors = model_prior or {
        hypothesis: 1.0 / len(CANDIDATE_MODELS) for hypothesis in CANDIDATE_MODELS
    }
    if set(priors) != set(CANDIDATE_MODELS):
        raise ValueError("model_prior must specify exactly the four candidate models")
    normalized: dict[Hypothesis, float] = {}
    total = 0.0
    for hypothesis in CANDIDATE_MODELS:
        weight = require_finite_real(priors[hypothesis], f"prior[{hypothesis}]")
        if weight < 0.0:
            raise ValueError("model prior weights must be non-negative")
        normalized[hypothesis] = weight
        total += weight
    if total <= 0.0:
        raise ValueError("model prior weights must have positive sum")
    for hypothesis in CANDIDATE_MODELS:
        normalized[hypothesis] /= total

    log_evidence = {
        Hypothesis.drift: log_evidence_drift(config, series),
        Hypothesis.selection: log_evidence_selection(config, series),
        Hypothesis.mutation: log_evidence_mutation(config, series),
        Hypothesis.migration: log_evidence_migration(config, series),
    }
    log_joint = {
        hypothesis: math.log(normalized[hypothesis]) + log_evidence[hypothesis]
        for hypothesis in CANDIDATE_MODELS
    }
    log_marginal = logsumexp(list(log_joint.values()))
    posterior = {
        hypothesis: math.exp(log_joint[hypothesis] - log_marginal)
        for hypothesis in CANDIDATE_MODELS
    }
    return ModelComparisonResult(log_evidence=log_evidence, posterior=posterior)
