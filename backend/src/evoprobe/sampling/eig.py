"""Exact expected information gain (EIG) for future sampling times.

For each candidate time the latent state is propagated from the final observation under
every family/parameterization, the future observation is enumerated exactly, and EIG is
the mutual information between the future observation and the model-family label:

    EIG(t) = sum_y p(y) sum_H p(H | y, D) log[ p(H | y, D) / p(H | D) ]

Theoretical EIG is non-negative, but finite-precision estimates can be slightly negative
and are reported unclamped. Ties and near-ties are flagged, never broken by noise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.data import DatasetRecord
from evoprobe.inference.comparison import ModelComparisonResult
from evoprobe.inference.filter import forward_filter
from evoprobe.models import HYPOTHESES, Hypothesis, ParameterSet, transition_matrix

DEFAULT_TIE_TOLERANCE = 1e-12
DEFAULT_NEAR_TIE_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class CandidateEIG:
    """Information gain expected from one future sampling time."""

    generation: int
    eig: float
    predictive_log_probabilities: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class EIGResult:
    """Ranked candidates with the deterministic recommendation and tie flags."""

    candidates: tuple[CandidateEIG, ...]
    recommended_generation: int
    sample_size: int
    family_posterior: dict[Hypothesis, float]
    tied_generations: tuple[int, ...]
    near_tied_generations: tuple[int, ...]
    tie_tolerance: float
    near_tie_tolerance: float


@dataclass(frozen=True, slots=True)
class _ParameterState:
    hypothesis: Hypothesis
    parameters: ParameterSet
    family_posterior: float
    parameter_posterior: float
    state: NDArray[np.float64]
    transition: NDArray[np.float64]


def _emission_log_matrix(m: int, sample_size: int) -> NDArray[np.float64]:
    """Log binomial masses, shape ``(sample_size + 1, m + 1)``."""
    counts = np.arange(sample_size + 1, dtype=np.float64)
    base = (
        math.lgamma(sample_size + 1)
        - np.array([math.lgamma(k + 1) for k in range(sample_size + 1)])
        - np.array([math.lgamma(sample_size - k + 1) for k in range(sample_size + 1)])
    )
    p = np.arange(m + 1, dtype=np.float64) / m
    interior = (p > 0.0) & (p < 1.0)
    log_p = np.where(interior, np.log(np.where(interior, p, 1.0)), 0.0)
    log_1mp = np.where(interior, np.log1p(-np.where(interior, p, 0.0)), 0.0)
    matrix: NDArray[np.float64]
    with np.errstate(invalid="ignore"):
        matrix = (
            base[:, None]
            + counts[:, None] * log_p[None, :]
            + (sample_size - counts)[:, None] * log_1mp[None, :]
        )
    matrix[:, 0] = np.where(counts == 0, 0.0, -math.inf)
    matrix[:, m] = np.where(counts == sample_size, 0.0, -math.inf)
    return matrix


def _logsumexp_rows(values: NDArray[np.float64]) -> NDArray[np.float64]:
    maxima = values.max(axis=1)
    shifted = values - maxima[:, None]
    with np.errstate(invalid="ignore"):
        sums = np.exp(shifted).sum(axis=1)
    return np.where(np.isfinite(maxima), maxima + np.log(sums), -math.inf)


def _logsumexp_columns(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return _logsumexp_rows(values.T)


def _collect_states(
    record: DatasetRecord, comparison: ModelComparisonResult
) -> tuple[_ParameterState, ...]:
    metadata = record.metadata
    if metadata.initial_copies is None:
        raise ValueError("dataset metadata must declare initial_copies")
    m = metadata.allele_copy_count
    initial_generation = metadata.baseline.generation if metadata.baseline else 0
    states: list[_ParameterState] = []
    for hypothesis in HYPOTHESES:
        family_posterior = comparison.posterior[hypothesis]
        for entry in comparison.parameter_posteriors[hypothesis]:
            if family_posterior <= 0.0 or entry.posterior <= 0.0:
                continue
            matrix = transition_matrix(m, hypothesis, entry.parameters)
            filtered = forward_filter(
                matrix,
                record.observations,
                metadata.initial_copies,
                initial_generation=initial_generation,
            )
            if not math.isfinite(filtered.log_likelihood):
                continue
            states.append(
                _ParameterState(
                    hypothesis=hypothesis,
                    parameters=entry.parameters,
                    family_posterior=family_posterior,
                    parameter_posterior=entry.posterior,
                    state=filtered.state_probabilities,
                    transition=matrix,
                )
            )
    if not states:
        raise ValueError("no family has positive posterior mass")
    return tuple(states)


def _family_log_predictive(
    states: Sequence[_ParameterState],
    candidate_generation: int,
    last_generation: int,
    emission: NDArray[np.float64],
) -> NDArray[np.float64]:
    gap = candidate_generation - last_generation
    if gap < 0:
        raise ValueError("candidate generations must not precede the final observation")
    log_terms: list[NDArray[np.float64]] = []
    for state in states:
        propagated = (
            state.state @ np.linalg.matrix_power(state.transition, gap)
            if gap > 0
            else state.state
        )
        log_alpha = np.where(
            propagated > 0.0,
            np.log(np.where(propagated > 0.0, propagated, 1.0)),
            -math.inf,
        )
        log_terms.append(
            math.log(state.parameter_posterior) + _logsumexp_rows(log_alpha[None, :] + emission)
        )
    return _logsumexp_columns(np.vstack(log_terms))


def _candidate_eig(
    states: Sequence[_ParameterState],
    candidate_generation: int,
    last_generation: int,
    m: int,
    sample_size: int,
) -> CandidateEIG:
    emission = _emission_log_matrix(m, sample_size)
    families = [
        hypothesis
        for hypothesis in HYPOTHESES
        if any(state.hypothesis is hypothesis for state in states)
    ]
    family_log_predictive = np.vstack(
        [
            _family_log_predictive(
                [state for state in states if state.hypothesis is hypothesis],
                candidate_generation,
                last_generation,
                emission,
            )
            for hypothesis in families
        ]
    )
    family_prior = np.array(
        [
            next(state.family_posterior for state in states if state.hypothesis is hypothesis)
            for hypothesis in families
        ],
        dtype=np.float64,
    )
    log_joint = np.log(family_prior)[:, None] + family_log_predictive
    log_predictive = _logsumexp_columns(log_joint)
    with np.errstate(invalid="ignore"):
        log_posterior = log_joint - log_predictive[None, :]
        joint = np.exp(log_joint)
        contribution = np.where(
            joint > 0.0,
            joint * (log_posterior - np.log(family_prior)[:, None]),
            0.0,
        )
    return CandidateEIG(
        generation=candidate_generation,
        eig=float(contribution.sum()),
        predictive_log_probabilities=log_predictive,
    )


def expected_information_gain(
    record: DatasetRecord,
    comparison: ModelComparisonResult,
    candidate_generations: Sequence[int],
    *,
    sample_size: int,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
    near_tie_tolerance: float = DEFAULT_NEAR_TIE_TOLERANCE,
) -> EIGResult:
    """Rank candidate future sampling times by exact EIG.

    ``comparison`` must have been computed from ``record``. The future observation is
    assumed to use the same ``sample_size`` at every candidate time.
    """
    if not candidate_generations:
        raise ValueError("at least one candidate generation is required")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if tie_tolerance < 0.0 or near_tie_tolerance < tie_tolerance:
        raise ValueError("tolerances must satisfy 0 <= tie <= near-tie")
    metadata = record.metadata
    m = metadata.allele_copy_count
    if len({observation.group for observation in record.observations}) > 1:
        raise ValueError(
            "expected information gain for grouped datasets is not yet implemented"
        )
    states = _collect_states(record, comparison)
    last_generation = max(
        observation.generation for observation in record.observations
    )
    candidates = tuple(
        _candidate_eig(states, int(generation), last_generation, m, sample_size)
        for generation in candidate_generations
    )
    maximum = max(candidate.eig for candidate in candidates)
    at_maximum = tuple(
        candidate.generation
        for candidate in candidates
        if abs(candidate.eig - maximum) <= tie_tolerance
    )
    near_at_maximum = tuple(
        candidate.generation
        for candidate in candidates
        if abs(candidate.eig - maximum) <= near_tie_tolerance
    )
    return EIGResult(
        candidates=candidates,
        recommended_generation=at_maximum[0],
        sample_size=sample_size,
        family_posterior={
            hypothesis: comparison.posterior[hypothesis] for hypothesis in HYPOTHESES
        },
        tied_generations=at_maximum if len(at_maximum) > 1 else (),
        near_tied_generations=near_at_maximum if len(near_at_maximum) > 1 else (),
        tie_tolerance=tie_tolerance,
        near_tie_tolerance=near_tie_tolerance,
    )


def recommend_sampling(
    record: DatasetRecord,
    comparison: ModelComparisonResult,
    *,
    sample_size: int | None = None,
) -> EIGResult:
    """Recommend among the dataset's declared candidate times.

    The future sample size defaults to the final observation's sample size.
    """
    candidates = record.metadata.candidate_generations
    if not candidates:
        raise ValueError("dataset metadata declares no candidate generations")
    resolved_sample_size = sample_size or record.observations[-1].sample_size
    return expected_information_gain(
        record,
        comparison,
        candidates,
        sample_size=resolved_sample_size,
    )
