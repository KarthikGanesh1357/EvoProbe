"""Marginal likelihoods and Bayesian comparison across the four model families.

For family ``H`` with grid ``theta_k`` and equal within-family weights ``w_k``:

    p(D | H) = sum_k w_k * p(D | H, theta_k)

Everything is accumulated in log space. The family posterior is
``p(H | D) ∝ p(H) * p(D | H)`` with equal family priors by default.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from evoprobe.core.validation import require_finite_real
from evoprobe.data import Observation
from evoprobe.inference.filter import forward_filter, logsumexp
from evoprobe.models import (
    DEFAULT_GRIDS,
    HYPOTHESES,
    Hypothesis,
    ParameterGrid,
    ParameterSet,
    transition_matrix,
)


@dataclass(frozen=True, slots=True)
class ParameterPosterior:
    """One grid point's evidence and its weight conditional on its family."""

    parameters: ParameterSet
    log_evidence: float
    posterior: float


@dataclass(frozen=True, slots=True)
class ModelComparisonResult:
    """Normalized family posteriors, log evidences, and within-family weights."""

    log_evidence: dict[Hypothesis, float]
    posterior: dict[Hypothesis, float]
    log_marginal: float
    parameter_posteriors: dict[Hypothesis, tuple[ParameterPosterior, ...]]
    family_prior: dict[Hypothesis, float]
    grids: dict[Hypothesis, ParameterGrid]


def normalize_log_weights(
    log_weights: Sequence[float],
) -> tuple[float, tuple[float, ...]]:
    """Return ``(log_normalizer, weights)``; all ``-inf`` input yields zero weights."""
    normalizer = logsumexp(log_weights)
    if normalizer == -math.inf:
        return -math.inf, tuple(0.0 for _ in log_weights)
    return normalizer, tuple(math.exp(weight - normalizer) for weight in log_weights)


def _log(value: float) -> float:
    return -math.inf if value <= 0.0 else math.log(value)


def normalize_prior(prior: Mapping[Hypothesis, float] | None) -> dict[Hypothesis, float]:
    """Validate and normalize a family prior over exactly the four hypotheses."""
    weights = (
        {hypothesis: 1.0 / len(HYPOTHESES) for hypothesis in HYPOTHESES}
        if prior is None
        else {hypothesis: prior[hypothesis] for hypothesis in prior}
    )
    if set(weights) != set(HYPOTHESES):
        raise ValueError("family prior must specify exactly the four candidate models")
    validated = {
        hypothesis: require_finite_real(weights[hypothesis], f"prior[{hypothesis}]")
        for hypothesis in HYPOTHESES
    }
    if any(weight < 0.0 for weight in validated.values()):
        raise ValueError("family prior weights must be non-negative")
    total = sum(validated.values())
    if total <= 0.0:
        raise ValueError("family prior weights must have positive sum")
    return {hypothesis: validated[hypothesis] / total for hypothesis in HYPOTHESES}


def normalize_family_posterior(
    log_evidence: Mapping[Hypothesis, float],
    family_prior: Mapping[Hypothesis, float],
) -> tuple[dict[Hypothesis, float], float]:
    """Return the normalized family posterior and its log marginal likelihood."""
    log_joint = {
        hypothesis: _log(family_prior[hypothesis]) + log_evidence[hypothesis]
        for hypothesis in HYPOTHESES
    }
    log_marginal = logsumexp(list(log_joint.values()))
    if log_marginal == -math.inf:
        raise ValueError("observations are impossible under every candidate model")
    posterior = {
        hypothesis: math.exp(log_joint[hypothesis] - log_marginal)
        for hypothesis in HYPOTHESES
    }
    return posterior, log_marginal


def family_log_evidence_from_likelihoods(
    hypothesis: Hypothesis,
    grid: ParameterGrid,
    log_likelihood: Callable[[ParameterSet], float],
) -> tuple[float, tuple[ParameterPosterior, ...]]:
    """Combine grid-point log likelihoods into one family's marginal likelihood."""
    if not grid:
        raise ValueError(f"the {hypothesis.value} parameter grid must not be empty")
    log_weight = -math.log(len(grid))
    log_terms = [log_weight + log_likelihood(parameters) for parameters in grid]
    evidence, weights = normalize_log_weights(log_terms)
    entries = tuple(
        ParameterPosterior(parameters=parameters, log_evidence=term, posterior=weight)
        for parameters, term, weight in zip(grid, log_terms, weights, strict=True)
    )
    return evidence, entries


def finalize_comparison(
    log_evidence: dict[Hypothesis, float],
    parameter_posteriors: dict[Hypothesis, tuple[ParameterPosterior, ...]],
    family_prior: dict[Hypothesis, float],
    grids: dict[Hypothesis, ParameterGrid],
) -> ModelComparisonResult:
    """Normalize family posteriors and package a comparison result."""
    posterior, log_marginal = normalize_family_posterior(log_evidence, family_prior)
    return ModelComparisonResult(
        log_evidence=log_evidence,
        posterior=posterior,
        log_marginal=log_marginal,
        parameter_posteriors=parameter_posteriors,
        family_prior=family_prior,
        grids=grids,
    )


def family_log_evidence(
    m: int,
    observations: Sequence[Observation],
    initial_copies: int,
    hypothesis: Hypothesis,
    grid: ParameterGrid,
    *,
    initial_generation: int = 0,
) -> tuple[float, tuple[ParameterPosterior, ...]]:
    """Marginal likelihood of one family and the conditional posterior over its grid."""
    return family_log_evidence_from_likelihoods(
        hypothesis,
        grid,
        lambda parameters: forward_filter(
            transition_matrix(m, hypothesis, parameters),
            observations,
            initial_copies,
            initial_generation=initial_generation,
        ).log_likelihood,
    )


def compare_models(
    m: int,
    observations: Sequence[Observation],
    initial_copies: int,
    *,
    initial_generation: int = 0,
    family_prior: Mapping[Hypothesis, float] | None = None,
    grids: Mapping[Hypothesis, ParameterGrid] | None = None,
) -> ModelComparisonResult:
    """Compare the four families with equal family priors by default."""
    active_grids = dict(DEFAULT_GRIDS if grids is None else grids)
    if set(active_grids) != set(HYPOTHESES):
        raise ValueError("grids must specify exactly the four candidate models")
    prior = normalize_prior(family_prior)
    log_evidence: dict[Hypothesis, float] = {}
    parameter_posteriors: dict[Hypothesis, tuple[ParameterPosterior, ...]] = {}
    for hypothesis in HYPOTHESES:
        evidence, entries = family_log_evidence(
            m,
            observations,
            initial_copies,
            hypothesis,
            active_grids[hypothesis],
            initial_generation=initial_generation,
        )
        log_evidence[hypothesis] = evidence
        parameter_posteriors[hypothesis] = entries
    return finalize_comparison(log_evidence, parameter_posteriors, prior, active_grids)
