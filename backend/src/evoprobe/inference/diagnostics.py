"""Identifiability and prior-sensitivity diagnostics for model comparison.

Diagnostics never decide which mechanism is biologically true. They report how concentrated
the evidence is, how far the ranking is from noise, whether the posterior depends on the
family prior, and whether the fitted grid point sits at the edge of its fixed grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from evoprobe.inference.comparison import ModelComparisonResult, normalize_family_posterior
from evoprobe.models import HYPOTHESES, Hypothesis

DISPERSED_POSTERIOR_THRESHOLD = 0.5
WEAK_EVIDENCE_LOG_BAYES_FACTOR = 1.0
PRIOR_PERTURBATION_FACTOR = 2.0
PRIOR_SENSITIVITY_THRESHOLD = 0.1


@dataclass(frozen=True, slots=True)
class IdentifiabilityDiagnostics:
    """Summary of how well the data separate the candidate families."""

    entropy_nats: float
    effective_models: float
    max_posterior: float
    max_posterior_hypothesis: Hypothesis
    runner_up_hypothesis: Hypothesis
    top_two_margin: float
    top_two_log_bayes_factor: float
    prior_sensitivity: dict[Hypothesis, float]
    warnings: tuple[str, ...]


def posterior_entropy(posterior: dict[Hypothesis, float]) -> float:
    """Shannon entropy of the family posterior in nats."""
    return -sum(p * math.log(p) for p in posterior.values() if p > 0.0)


def prior_sensitivity(comparison: ModelComparisonResult) -> dict[Hypothesis, float]:
    """Largest posterior change per family when one family prior is doubled at a time."""
    sensitivity = {hypothesis: 0.0 for hypothesis in HYPOTHESES}
    for perturbed in HYPOTHESES:
        weights = {
            hypothesis: comparison.family_prior[hypothesis]
            * (PRIOR_PERTURBATION_FACTOR if hypothesis is perturbed else 1.0)
            for hypothesis in HYPOTHESES
        }
        total = sum(weights.values())
        perturbed_prior = {hypothesis: weight / total for hypothesis, weight in weights.items()}
        perturbed_posterior, _ = normalize_family_posterior(
            comparison.log_evidence, perturbed_prior
        )
        for hypothesis in HYPOTHESES:
            delta = abs(perturbed_posterior[hypothesis] - comparison.posterior[hypothesis])
            sensitivity[hypothesis] = max(sensitivity[hypothesis], delta)
    return sensitivity


def _grid_boundary_warnings(comparison: ModelComparisonResult) -> tuple[str, ...]:
    warnings: list[str] = []
    for hypothesis in HYPOTHESES:
        entries = comparison.parameter_posteriors[hypothesis]
        if len(entries) < 2:
            continue
        best = max(entries, key=lambda entry: entry.posterior)
        for index, value in enumerate(best.parameters):
            coordinate_values = sorted(
                {parameters[index] for parameters in comparison.grids[hypothesis]}
            )
            if len(coordinate_values) < 2:
                continue
            if value in (coordinate_values[0], coordinate_values[-1]):
                warnings.append(
                    f"{hypothesis.value} parameter {index} = {value} is at the edge of "
                    f"the fixed grid; the posterior may lie outside it"
                )
    return tuple(warnings)


def diagnose(
    comparison: ModelComparisonResult,
    *,
    m: int,
    initial_copies: int,
) -> IdentifiabilityDiagnostics:
    """Compute identifiability diagnostics and human-readable warnings."""
    ranked = sorted(HYPOTHESES, key=lambda h: comparison.posterior[h], reverse=True)
    best, second = ranked[0], ranked[1]
    entropy = posterior_entropy(comparison.posterior)
    sensitivity = prior_sensitivity(comparison)
    top_two_log_bayes_factor = comparison.log_evidence[best] - comparison.log_evidence[second]
    warnings: list[str] = []

    if initial_copies in (0, m):
        warnings.append(
            f"the initial state is fixed at {'loss' if initial_copies == 0 else 'fixation'} "
            f"(X_0 = {initial_copies}); the mechanisms are not identifiable from this series"
        )
    if comparison.posterior[best] < DISPERSED_POSTERIOR_THRESHOLD:
        warnings.append(
            f"posterior support is dispersed (max {comparison.posterior[best]:.3f}); "
            f"the families are weakly identifiable"
        )
    if top_two_log_bayes_factor < WEAK_EVIDENCE_LOG_BAYES_FACTOR:
        warnings.append(
            f"{best.value} and {second.value} are within one log unit of evidence "
            f"(log BF = {top_two_log_bayes_factor:.3f}); do not interpret the ranking"
        )
    worst_sensitivity = max(sensitivity.values())
    if worst_sensitivity > PRIOR_SENSITIVITY_THRESHOLD:
        warnings.append(
            f"the posterior is prior-sensitive (max change {worst_sensitivity:.3f}); "
            f"report the family prior alongside any conclusion"
        )
    zero_evidence = tuple(
        hypothesis.value
        for hypothesis in HYPOTHESES
        if comparison.log_evidence[hypothesis] == -math.inf
    )
    if zero_evidence:
        warnings.append(
            f"zero marginal likelihood under the fixed grids for: {', '.join(zero_evidence)}"
        )
    warnings.extend(_grid_boundary_warnings(comparison))

    return IdentifiabilityDiagnostics(
        entropy_nats=entropy,
        effective_models=math.exp(entropy),
        max_posterior=comparison.posterior[best],
        max_posterior_hypothesis=best,
        runner_up_hypothesis=second,
        top_two_margin=comparison.posterior[best] - comparison.posterior[second],
        top_two_log_bayes_factor=top_two_log_bayes_factor,
        prior_sensitivity=sensitivity,
        warnings=tuple(warnings),
    )
