"""Posterior over combined-mechanism parameterizations.

The prior is equal over the fixed parameter grid, so mechanism activation probabilities
inherit the grid composition (each mechanism's activation probability is the summed
posterior over the parameterizations in which it is active). That composition is
reported with the result rather than assumed benign.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from evoprobe.data import Observation
from evoprobe.inference.comparison import normalize_log_weights
from evoprobe.inference.filter import forward_filter
from evoprobe.models.combined import (
    CombinedParameters,
    combined_parameter_grid,
    combined_transition_matrix,
)


@dataclass(frozen=True, slots=True)
class CombinedParameterPosterior:
    """One combined parameterization's evidence and normalized posterior weight."""

    parameters: CombinedParameters
    log_evidence: float
    posterior: float


@dataclass(frozen=True, slots=True)
class CombinedModelResult:
    """Posterior over the combined grid and derived mechanism diagnostics."""

    parameter_posteriors: tuple[CombinedParameterPosterior, ...]
    log_marginal: float
    mechanism_probabilities: dict[str, float]
    all_off_posterior: float
    entropy_nats: float
    effective_parameterizations: float
    max_posterior: float
    max_posterior_parameters: CombinedParameters


def compare_combined_models(
    m: int,
    observations: Sequence[Observation],
    initial_copies: int,
    *,
    initial_generation: int = 0,
    grid: tuple[CombinedParameters, ...] | None = None,
) -> CombinedModelResult:
    """Score the combined grid with the exact forward filter and equal grid prior."""
    parameterizations = grid if grid is not None else combined_parameter_grid()
    if not parameterizations:
        raise ValueError("combined parameter grid must not be empty")
    log_weight = -math.log(len(parameterizations))
    log_terms = [
        log_weight
        + forward_filter(
            combined_transition_matrix(m, parameters),
            observations,
            initial_copies,
            initial_generation=initial_generation,
        ).log_likelihood
        for parameters in parameterizations
    ]
    log_marginal, weights = normalize_log_weights(log_terms)
    if log_marginal == -math.inf:
        raise ValueError("observations are impossible under every combined parameterization")
    entries = tuple(
        CombinedParameterPosterior(parameters=parameters, log_evidence=term, posterior=weight)
        for parameters, term, weight in zip(parameterizations, log_terms, weights, strict=True)
    )
    entropy = -sum(weight * math.log(weight) for weight in weights if weight > 0.0)
    mechanism_probabilities = {
        "mutation": sum(e.posterior for e in entries if e.parameters.mutation_active),
        "migration": sum(e.posterior for e in entries if e.parameters.migration_active),
        "selection": sum(e.posterior for e in entries if e.parameters.selection_active),
    }
    all_off = sum(
        entry.posterior
        for entry in entries
        if entry.parameters.activation_signature() == (False, False, False)
    )
    best = max(entries, key=lambda entry: entry.posterior)
    return CombinedModelResult(
        parameter_posteriors=entries,
        log_marginal=log_marginal,
        mechanism_probabilities=mechanism_probabilities,
        all_off_posterior=all_off,
        entropy_nats=entropy,
        effective_parameterizations=math.exp(entropy),
        max_posterior=best.posterior,
        max_posterior_parameters=best.parameters,
    )
