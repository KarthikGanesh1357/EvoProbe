"""Exact expected information gain for the synthetic EvoProbe MVP.

The acquisition objective is mutual information between the model-family label and the
next binomial observation. Every candidate time is evaluated by propagating the filtered
latent state distribution under each fixed-grid parameter value, weighting parameter
values by their posterior weights, and enumerating all possible observed focal counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.inference.hmm import (
    CANDIDATE_MODELS,
    DEFAULT_MIGRATION_GRID,
    DEFAULT_MUTATION_GRID,
    DEFAULT_SELECTION_GRID,
    Hypothesis,
    ObservationSeries,
    binomial_log_pmf,
    forward_filter,
    logsumexp,
)
from evoprobe.simulation.migration import MigrationConfig, migration_transition_matrix
from evoprobe.simulation.mutation import MutationConfig, mutation_transition_matrix
from evoprobe.simulation.selection import SelectionConfig, selection_transition_matrix
from evoprobe.simulation.wright_fisher import WrightFisherConfig, transition_matrix

EIG_UNITS = "nats"
EIG_TIE_TOLERANCE = 1e-12
EIG_NEAR_TIE_TOLERANCE = 1e-6


def nats_to_bits(nats: float) -> float:
    """Convert nats to bits."""
    return nats / math.log(2.0)


@dataclass(frozen=True, slots=True)
class EIGCandidate:
    """Expected information gain for one future sampling time."""

    generation: int
    eig: float
    predictive_probabilities: tuple[float, ...]
    family_predictive_probabilities: dict[Hypothesis, tuple[float, ...]]
    tied_for_maximum: bool
    near_tied_for_maximum: bool


@dataclass(frozen=True, slots=True)
class EIGResult:
    """All candidate EIG values and an explicit deterministic recommendation."""

    candidates: tuple[EIGCandidate, ...]
    recommended_generation: int
    tie_tolerance: float
    near_tie_tolerance: float
    units: str = EIG_UNITS


@dataclass(frozen=True, slots=True)
class _ParameterComponent:
    label: str
    log_prior: float
    log_likelihood: float
    state_probabilities: NDArray[np.float64]
    matrix: NDArray[np.float64]


def _family_components(
    config: WrightFisherConfig,
    series: ObservationSeries,
    hypothesis: Hypothesis,
    selection_grid: tuple[float, ...],
    mutation_grid: tuple[tuple[float, float], ...],
    migration_grid: tuple[tuple[float, float], ...],
) -> tuple[_ParameterComponent, ...]:
    m = config.allele_copy_count
    if hypothesis is Hypothesis.drift:
        matrix = transition_matrix(config)
        filtered = forward_filter(matrix, series, series.initial_copies, m)
        return (
            _ParameterComponent(
                label="drift",
                log_prior=0.0,
                log_likelihood=filtered.log_likelihood,
                state_probabilities=filtered.state_probabilities,
                matrix=matrix,
            ),
        )
    if hypothesis is Hypothesis.selection:
        if not selection_grid:
            raise ValueError("selection grid must not be empty")
        components = []
        for coefficient in selection_grid:
            matrix = selection_transition_matrix(SelectionConfig(config, coefficient))
            filtered = forward_filter(matrix, series, series.initial_copies, m)
            components.append(
                _ParameterComponent(
                    label=f"s={coefficient}",
                    log_prior=-math.log(len(selection_grid)),
                    log_likelihood=filtered.log_likelihood,
                    state_probabilities=filtered.state_probabilities,
                    matrix=matrix,
                )
            )
        return tuple(components)
    if hypothesis is Hypothesis.mutation:
        if not mutation_grid:
            raise ValueError("mutation grid must not be empty")
        components = []
        for u, v in mutation_grid:
            matrix = mutation_transition_matrix(MutationConfig(config, u, v))
            filtered = forward_filter(matrix, series, series.initial_copies, m)
            components.append(
                _ParameterComponent(
                    label=f"u={u},v={v}",
                    log_prior=-math.log(len(mutation_grid)),
                    log_likelihood=filtered.log_likelihood,
                    state_probabilities=filtered.state_probabilities,
                    matrix=matrix,
                )
            )
        return tuple(components)
    if not migration_grid:
        raise ValueError("migration grid must not be empty")
    components = []
    for migration_rate, source_frequency in migration_grid:
        matrix = migration_transition_matrix(
            MigrationConfig(config, migration_rate, source_frequency)
        )
        filtered = forward_filter(matrix, series, series.initial_copies, m)
        components.append(
            _ParameterComponent(
                label=f"m={migration_rate},q={source_frequency}",
                log_prior=-math.log(len(migration_grid)),
                log_likelihood=filtered.log_likelihood,
                state_probabilities=filtered.state_probabilities,
                matrix=matrix,
            )
        )
    return tuple(components)


def _logsumexp_rows(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    maxima = rows.max(axis=0)
    finite = np.isfinite(maxima)
    result = np.full(maxima.shape, -math.inf, dtype=np.float64)
    if np.any(finite):
        shifted = rows[:, finite] - maxima[finite]
        result[finite] = maxima[finite] + np.log(np.exp(shifted).sum(axis=0))
    return result


def _predictive_log_probabilities(
    alpha: NDArray[np.float64],
    matrix: NDArray[np.float64],
    gap: int,
    future_sample_size: int,
    m: int,
) -> NDArray[np.float64]:
    """Compute log predictive probabilities P(future observation = y | data, model).

    Returns an array of length ``future_sample_size + 1``, where element ``y`` is the
    log predictive probability of observing ``y`` focal copies in a future sample of
    size ``future_sample_size``, marginalized over the latent allele-count state.
    """
    if gap < 0:
        raise ValueError("candidate generation must be after the final observation")
    if matrix.shape != (m + 1, m + 1):
        raise ValueError("transition matrix shape must be (M+1, M+1)")
    if future_sample_size < 1:
        raise ValueError("future_sample_size must be positive")
    future = alpha @ np.linalg.matrix_power(matrix, gap) if gap > 0 else alpha
    future = np.clip(future, 0.0, None)
    total = float(future.sum())
    if total <= 0.0:
        return np.full(future_sample_size + 1, -math.inf, dtype=np.float64)
    future /= total
    log_predictive = np.zeros(future_sample_size + 1, dtype=np.float64)
    for y in range(future_sample_size + 1):
        log_emissions = np.array(
            [
                binomial_log_pmf(y, future_sample_size, x / m)
                for x in range(m + 1)
            ],
            dtype=np.float64,
        )
        log_predictive[y] = logsumexp(log_emissions + np.log(future + np.finfo(float).tiny))
    log_normalizer = logsumexp(log_predictive)
    if log_normalizer == -math.inf:
        raise ValueError("predictive distribution has zero total probability")
    return log_predictive - log_normalizer


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities[probabilities > 0.0]
    return float(-np.sum(positive * np.log(positive)))


def _candidate_eig(
    config: WrightFisherConfig,
    series: ObservationSeries,
    posterior: dict[Hypothesis, float],
    generation: int,
    future_sample_size: int,
    components_by_family: dict[Hypothesis, tuple[_ParameterComponent, ...]],
) -> EIGCandidate:
    m = config.allele_copy_count
    last_generation = series.observations[-1].generation
    gap = generation - last_generation
    family_log_predictive: dict[Hypothesis, NDArray[np.float64]] = {}
    for hypothesis in CANDIDATE_MODELS:
        components = components_by_family[hypothesis]
        log_evidence = logsumexp(
            [component.log_prior + component.log_likelihood for component in components]
        )
        parameter_rows = []
        for component in components:
            log_parameter_posterior = (
                component.log_prior + component.log_likelihood - log_evidence
            )
            log_prediction = _predictive_log_probabilities(
                component.state_probabilities,
                component.matrix,
                gap,
                future_sample_size,
                m,
            )
            parameter_rows.append(log_parameter_posterior + log_prediction)
        family_log_predictive[hypothesis] = _logsumexp_rows(np.vstack(parameter_rows))

    family_matrix = np.vstack(
        [
            math.log(posterior[hypothesis]) + family_log_predictive[hypothesis]
            for hypothesis in CANDIDATE_MODELS
        ]
    )
    log_predictive = _logsumexp_rows(family_matrix)
    log_normalizer = logsumexp(log_predictive.tolist())
    if log_normalizer == -math.inf:
        raise ValueError("predictive distribution has zero total probability")
    predictive = np.exp(log_predictive - log_normalizer)
    predictive /= predictive.sum()

    prior_entropy = _entropy(
        np.array([posterior[hypothesis] for hypothesis in CANDIDATE_MODELS])
    )
    eig = 0.0
    for focal_count, observation_probability in enumerate(predictive):
        if observation_probability <= 0.0:
            continue
        family_joint = np.array(
            [
                posterior[hypothesis]
                * math.exp(float(family_log_predictive[hypothesis][focal_count]))
                for hypothesis in CANDIDATE_MODELS
            ]
        )
        joint_total = float(family_joint.sum())
        if joint_total <= 0.0:
            continue
        posterior_after = family_joint / joint_total
        eig += float(observation_probability) * (
            prior_entropy - _entropy(posterior_after)
        )
    if not math.isfinite(eig):
        raise ValueError("EIG calculation produced a non-finite value")

    family_predictive = {
        hypothesis: tuple(float(value) for value in np.exp(family_log_predictive[hypothesis]))
        for hypothesis in CANDIDATE_MODELS
    }
    return EIGCandidate(
        generation=generation,
        eig=eig,
        predictive_probabilities=tuple(float(value) for value in predictive),
        family_predictive_probabilities=family_predictive,
        tied_for_maximum=False,
        near_tied_for_maximum=False,
    )


def expected_information_gain(
    config: WrightFisherConfig,
    series: ObservationSeries,
    posterior: dict[Hypothesis, float],
    candidate_generations: tuple[int, ...],
    future_sample_size: int,
    *,
    selection_grid: tuple[float, ...] = DEFAULT_SELECTION_GRID,
    mutation_grid: tuple[tuple[float, float], ...] = DEFAULT_MUTATION_GRID,
    migration_grid: tuple[tuple[float, float], ...] = DEFAULT_MIGRATION_GRID,
    tie_tolerance: float = EIG_TIE_TOLERANCE,
    near_tie_tolerance: float = EIG_NEAR_TIE_TOLERANCE,
) -> EIGResult:
    """Enumerate EIG for all candidate future sampling times.

    Candidate times must be strictly increasing and strictly after the last observation.
    The same future sample size is used for every candidate so comparisons are fair.
    Tiny negative values caused by floating-point roundoff are returned unchanged; they
    are not clamped to zero.
    """
    if not isinstance(config, WrightFisherConfig):
        raise TypeError("config must be a WrightFisherConfig")
    if config.allele_copy_count != config.population_size:
        raise ValueError("MVP EIG requires a haploid config")
    if not candidate_generations:
        raise ValueError("at least one candidate generation is required")
    if len(set(candidate_generations)) != len(candidate_generations):
        raise ValueError("candidate generations must be unique")
    previous = series.observations[-1].generation
    normalized_candidates: list[int] = []
    for generation in candidate_generations:
        value = require_integer(generation, "candidate_generation")
        if value <= previous:
            raise ValueError("candidate generations must be after the final observation")
        if normalized_candidates and value <= normalized_candidates[-1]:
            raise ValueError("candidate generations must be strictly increasing")
        normalized_candidates.append(value)
        previous = value
    sample_size = require_integer(future_sample_size, "future_sample_size")
    if sample_size <= 0 or sample_size > config.allele_copy_count:
        raise ValueError("future_sample_size must be between 1 and M")
    if set(posterior) != set(CANDIDATE_MODELS):
        raise ValueError("posterior must specify exactly the four candidate models")
    normalized_posterior: dict[Hypothesis, float] = {}
    total = 0.0
    for hypothesis in CANDIDATE_MODELS:
        weight = require_finite_real(posterior[hypothesis], f"posterior[{hypothesis}]")
        if weight < 0.0:
            raise ValueError("posterior probabilities must be non-negative")
        normalized_posterior[hypothesis] = weight
        total += weight
    if total <= 0.0:
        raise ValueError("posterior probabilities must have positive sum")
    for hypothesis in CANDIDATE_MODELS:
        normalized_posterior[hypothesis] /= total

    components_by_family = {
        hypothesis: _family_components(
            config,
            series,
            hypothesis,
            selection_grid,
            mutation_grid,
            migration_grid,
        )
        for hypothesis in CANDIDATE_MODELS
    }
    candidates = [
        _candidate_eig(
            config,
            series,
            normalized_posterior,
            generation,
            sample_size,
            components_by_family,
        )
        for generation in normalized_candidates
    ]
    maximum = max(candidate.eig for candidate in candidates)
    tied = [
        candidate for candidate in candidates if abs(candidate.eig - maximum) <= tie_tolerance
    ]
    near_tied = [
        candidate
        for candidate in candidates
        if candidate not in tied
        and abs(candidate.eig - maximum) <= near_tie_tolerance
    ]
    tied_generations = (
        {candidate.generation for candidate in tied} if len(tied) > 1 else set()
    )
    near_tied_generations = {candidate.generation for candidate in near_tied}
    candidates = [
        EIGCandidate(
            generation=candidate.generation,
            eig=candidate.eig,
            predictive_probabilities=candidate.predictive_probabilities,
            family_predictive_probabilities=candidate.family_predictive_probabilities,
            tied_for_maximum=candidate.generation in tied_generations,
            near_tied_for_maximum=candidate.generation in near_tied_generations,
        )
        for candidate in candidates
    ]
    recommended = next(candidate for candidate in candidates if candidate.eig == maximum)
    return EIGResult(
        candidates=tuple(candidates),
        recommended_generation=recommended.generation,
        tie_tolerance=tie_tolerance,
        near_tie_tolerance=near_tie_tolerance,
    )
