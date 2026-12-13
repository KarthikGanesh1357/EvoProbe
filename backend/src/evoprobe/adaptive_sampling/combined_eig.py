"""Exact EIG for the unified combined-mechanism posterior.

The predictive distributions use the same ``combined_transition_matrix`` kernel as
simulation and inference. The target is the combined parameterization label; mechanism
probabilities are reported separately by ``CombinedInferenceResult``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.adaptive_sampling.eig import (
    EIG_NEAR_TIE_TOLERANCE,
    EIG_TIE_TOLERANCE,
    EIG_UNITS,
    _entropy,
    _logsumexp_rows,
    _predictive_log_probabilities,
)
from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.inference.combined import (
    CombinedInferenceResult,
    CombinedParameterization,
)
from evoprobe.inference.hmm import ObservationSeries, forward_filter_from_distribution, logsumexp
from evoprobe.simulation.combined import CombinedConfig, combined_transition_matrix
from evoprobe.simulation.wright_fisher import Ploidy, WrightFisherConfig


@dataclass(frozen=True, slots=True)
class CombinedEIGCandidate:
    """EIG for one future sampling time under the combined posterior."""

    generation: int
    eig: float
    predictive_probabilities: tuple[float, ...]
    parameterization_predictive_probabilities: dict[
        CombinedParameterization, tuple[float, ...]
    ]
    tied_for_maximum: bool
    near_tied_for_maximum: bool


@dataclass(frozen=True, slots=True)
class CombinedEIGResult:
    """Combined-model EIG candidates and deterministic recommendation."""

    candidates: tuple[CombinedEIGCandidate, ...]
    recommended_generation: int
    tie_tolerance: float
    near_tie_tolerance: float
    units: str = EIG_UNITS


def _config(
    baseline: WrightFisherConfig,
    parameterization: CombinedParameterization,
) -> CombinedConfig:
    return CombinedConfig(
        baseline=baseline,
        selection_coefficient=parameterization.selection_coefficient,
        forward_mutation_rate=parameterization.forward_mutation_rate,
        backward_mutation_rate=parameterization.backward_mutation_rate,
        migration_rate=parameterization.migration_rate,
        source_frequency=parameterization.source_frequency,
    )


def _candidate_eig(
    baseline: WrightFisherConfig,
    series: ObservationSeries,
    initial_probabilities: NDArray[np.float64],
    normalized_posterior: dict[CombinedParameterization, float],
    generation: int,
    future_sample_size: int,
    *,
    initial_generation: int,
) -> CombinedEIGCandidate:
    m = baseline.allele_copy_count
    gap = generation - series.observations[-1].generation
    log_predictions: dict[CombinedParameterization, NDArray[np.float64]] = {}
    prediction_rows = []
    for parameterization, weight in normalized_posterior.items():
        if weight <= 0.0:
            continue
        matrix = combined_transition_matrix(_config(baseline, parameterization))
        filtered = forward_filter_from_distribution(
            matrix,
            series,
            initial_probabilities,
            m,
            initial_generation=initial_generation,
        )
        if filtered.log_likelihood == -math.inf:
            continue
        log_prediction = _predictive_log_probabilities(
            filtered.state_probabilities,
            matrix,
            gap,
            future_sample_size,
            m,
        )
        log_predictions[parameterization] = log_prediction
        prediction_rows.append(math.log(weight) + log_prediction)
    if not prediction_rows:
        raise ValueError("combined posterior has no parameterization with positive weight")

    log_predictive = _logsumexp_rows(np.vstack(prediction_rows))
    log_normalizer = logsumexp(log_predictive.tolist())
    if log_normalizer == -math.inf:
        raise ValueError("combined predictive distribution has zero total probability")
    predictive = np.exp(log_predictive - log_normalizer)
    predictive /= predictive.sum()

    prior_entropy = _entropy(np.array(list(normalized_posterior.values())))
    eig = 0.0
    for focal_count, observation_probability in enumerate(predictive):
        if observation_probability <= 0.0:
            continue
        joint = np.array(
            [
                normalized_posterior[parameterization]
                * math.exp(float(log_predictions[parameterization][focal_count]))
                for parameterization in log_predictions
            ]
        )
        total = float(joint.sum())
        if total <= 0.0:
            continue
        posterior_after = joint / total
        eig += float(observation_probability) * (
            prior_entropy - _entropy(posterior_after)
        )
    if not math.isfinite(eig):
        raise ValueError("combined EIG calculation produced a non-finite value")

    return CombinedEIGCandidate(
        generation=generation,
        eig=eig,
        predictive_probabilities=tuple(float(value) for value in predictive),
        parameterization_predictive_probabilities={
            parameterization: tuple(float(value) for value in np.exp(log_prediction))
            for parameterization, log_prediction in log_predictions.items()
        },
        tied_for_maximum=False,
        near_tied_for_maximum=False,
    )


def combined_expected_information_gain(
    baseline: WrightFisherConfig,
    series: ObservationSeries,
    initial_probabilities: NDArray[np.float64],
    inference: CombinedInferenceResult,
    candidate_generations: tuple[int, ...],
    future_sample_size: int,
    *,
    initial_generation: int = 0,
    tie_tolerance: float = EIG_TIE_TOLERANCE,
    near_tie_tolerance: float = EIG_NEAR_TIE_TOLERANCE,
) -> CombinedEIGResult:
    """Enumerate exact EIG over the supplied future sampling times."""
    if not isinstance(baseline, WrightFisherConfig):
        raise TypeError("baseline must be a WrightFisherConfig")
    if baseline.ploidy is not Ploidy.haploid:
        raise ValueError("combined EIG requires a haploid baseline")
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
    if sample_size <= 0 or sample_size > baseline.allele_copy_count:
        raise ValueError("future_sample_size must be between 1 and M")
    if set(inference.posterior) != set(inference.parameterizations):
        raise ValueError("posterior must specify every combined parameterization")
    posterior: dict[CombinedParameterization, float] = {}
    total = 0.0
    for parameterization in inference.parameterizations:
        weight = require_finite_real(
            inference.posterior[parameterization], "posterior weight"
        )
        if weight < 0.0:
            raise ValueError("posterior probabilities must be non-negative")
        posterior[parameterization] = weight
        total += weight
    if total <= 0.0:
        raise ValueError("posterior probabilities must have positive sum")
    normalized_posterior = {
        parameterization: weight / total
        for parameterization, weight in posterior.items()
    }

    candidates = [
        _candidate_eig(
            baseline,
            series,
            initial_probabilities,
            normalized_posterior,
            generation,
            sample_size,
            initial_generation=initial_generation,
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
        CombinedEIGCandidate(
            generation=candidate.generation,
            eig=candidate.eig,
            predictive_probabilities=candidate.predictive_probabilities,
            parameterization_predictive_probabilities=(
                candidate.parameterization_predictive_probabilities
            ),
            tied_for_maximum=candidate.generation in tied_generations,
            near_tied_for_maximum=candidate.generation in near_tied_generations,
        )
        for candidate in candidates
    ]
    recommended = next(candidate for candidate in candidates if candidate.eig == maximum)
    return CombinedEIGResult(
        candidates=tuple(candidates),
        recommended_generation=recommended.generation,
        tie_tolerance=tie_tolerance,
        near_tie_tolerance=near_tie_tolerance,
    )


__all__ = [
    "CombinedEIGCandidate",
    "CombinedEIGResult",
    "combined_expected_information_gain",
]
