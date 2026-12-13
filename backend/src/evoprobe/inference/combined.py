"""Fixed-grid Bayesian foundation for the unified combined-mechanism model.

This module estimates posterior support over combined parameterizations. It does not
replace the legacy standalone-family demo. Drift is always present in the transition
kernel; standing variation is represented by the initial-state distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.validation import require_finite_real
from evoprobe.inference.hmm import (
    ObservationSeries,
    forward_filter_from_distribution,
    logsumexp,
)
from evoprobe.simulation.combined import CombinedConfig, combined_transition_matrix
from evoprobe.simulation.initial_state import (
    InitialStateSummary,
    initial_state_summary,
)
from evoprobe.simulation.wright_fisher import Ploidy, WrightFisherConfig

DEFAULT_COMBINED_SELECTION_GRID: tuple[float, ...] = (
    -0.03,
    -0.01,
    0.0,
    0.01,
    0.03,
)
DEFAULT_COMBINED_MUTATION_GRID: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.01, 0.01),
    (0.02, 0.02),
    (0.01, 0.0),
    (0.0, 0.01),
)
DEFAULT_COMBINED_MIGRATION_GRID: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.05, 0.2),
    (0.05, 0.8),
    (0.1, 0.2),
    (0.1, 0.8),
)


@dataclass(frozen=True, slots=True)
class CombinedParameterization:
    """One point in the combined-mechanism parameter grid."""

    selection_coefficient: float = 0.0
    forward_mutation_rate: float = 0.0
    backward_mutation_rate: float = 0.0
    migration_rate: float = 0.0
    source_frequency: float = 0.0

    def __post_init__(self) -> None:
        coefficient = require_finite_real(
            self.selection_coefficient, "selection_coefficient"
        )
        if coefficient <= -1.0:
            raise ValueError("selection_coefficient must be greater than -1")
        object.__setattr__(self, "selection_coefficient", coefficient)
        for name in (
            "forward_mutation_rate",
            "backward_mutation_rate",
            "migration_rate",
            "source_frequency",
        ):
            value = require_finite_real(getattr(self, name), name)
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be between 0 and 1 inclusive")
            object.__setattr__(self, name, value)

    @property
    def mutation_active(self) -> bool:
        return self.forward_mutation_rate > 0.0 or self.backward_mutation_rate > 0.0

    @property
    def migration_active(self) -> bool:
        return self.migration_rate > 0.0

    @property
    def selection_active(self) -> bool:
        return self.selection_coefficient != 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "selection_coefficient": self.selection_coefficient,
            "forward_mutation_rate": self.forward_mutation_rate,
            "backward_mutation_rate": self.backward_mutation_rate,
            "migration_rate": self.migration_rate,
            "source_frequency": self.source_frequency,
        }


@dataclass(frozen=True, slots=True)
class CombinedInferenceResult:
    """Posterior over combined parameterizations plus identifiability diagnostics."""

    parameterizations: tuple[CombinedParameterization, ...]
    log_evidence: dict[CombinedParameterization, float]
    posterior: dict[CombinedParameterization, float]
    mechanism_probabilities: dict[str, float]
    all_off_posterior: float
    posterior_entropy: float
    effective_parameterizations: float
    max_posterior: float
    initial_state: InitialStateSummary

    def marginal(self, parameter: str) -> dict[float, float]:
        """Return the discrete posterior marginal for one parameter name."""
        if parameter not in {
            "selection_coefficient",
            "forward_mutation_rate",
            "backward_mutation_rate",
            "migration_rate",
            "source_frequency",
        }:
            raise ValueError(f"unknown parameter: {parameter}")
        marginal: dict[float, float] = {}
        for parameterization, weight in self.posterior.items():
            if parameter == "selection_coefficient":
                value = parameterization.selection_coefficient
            elif parameter == "forward_mutation_rate":
                value = parameterization.forward_mutation_rate
            elif parameter == "backward_mutation_rate":
                value = parameterization.backward_mutation_rate
            elif parameter == "migration_rate":
                value = parameterization.migration_rate
            else:
                value = parameterization.source_frequency
            marginal[value] = marginal.get(value, 0.0) + weight
        return marginal


def combined_parameter_grid(
    *,
    selection_grid: tuple[float, ...] = DEFAULT_COMBINED_SELECTION_GRID,
    mutation_grid: tuple[tuple[float, float], ...] = DEFAULT_COMBINED_MUTATION_GRID,
    migration_grid: tuple[tuple[float, float], ...] = DEFAULT_COMBINED_MIGRATION_GRID,
) -> tuple[CombinedParameterization, ...]:
    """Build a deterministic, de-duplicated Cartesian combined parameter grid."""
    if not selection_grid or not mutation_grid or not migration_grid:
        raise ValueError("combined grids must not be empty")
    unique: set[CombinedParameterization] = set()
    for coefficient in selection_grid:
        for u, v in mutation_grid:
            for migration_rate, source_frequency in migration_grid:
                canonical_source = 0.0 if migration_rate == 0.0 else source_frequency
                unique.add(
                    CombinedParameterization(
                        selection_coefficient=coefficient,
                        forward_mutation_rate=u,
                        backward_mutation_rate=v,
                        migration_rate=migration_rate,
                        source_frequency=canonical_source,
                    )
                )
    return tuple(
        sorted(
            unique,
            key=lambda item: (
                item.selection_coefficient,
                item.forward_mutation_rate,
                item.backward_mutation_rate,
                item.migration_rate,
                item.source_frequency,
            ),
        )
    )


def combined_mechanism_prior(
    *,
    grid: tuple[CombinedParameterization, ...] | None = None,
    activation_probability: float = 0.5,
) -> dict[CombinedParameterization, float]:
    """Build an independent mechanism-activation prior over a combined grid.

    Each of mutation, migration and selection is active with the supplied probability.
    Parameterizations sharing an activation pattern receive equal mass within that pattern.
    This prevents the number of grid values per process from silently determining its
    prior activation probability.
    """
    probability = require_finite_real(activation_probability, "activation_probability")
    if probability <= 0.0 or probability >= 1.0:
        raise ValueError("activation_probability must be between 0 and 1 exclusive")
    parameterizations = grid or combined_parameter_grid()
    if not parameterizations:
        raise ValueError("combined grid must not be empty")
    pattern_weights = {
        signature: (probability**sum(signature))
        * ((1.0 - probability) ** (3 - sum(signature)))
        for signature in _activation_signatures()
    }
    return _prior_from_pattern_weights(parameterizations, pattern_weights)


def _activation_signatures() -> tuple[tuple[bool, bool, bool], ...]:
    return tuple(
        (bool(mutation), bool(migration), bool(selection))
        for mutation in (0, 1)
        for migration in (0, 1)
        for selection in (0, 1)
    )


def _signature(
    parameterization: CombinedParameterization,
) -> tuple[bool, bool, bool]:
    return (
        parameterization.mutation_active,
        parameterization.migration_active,
        parameterization.selection_active,
    )


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _prior_from_pattern_weights(
    parameterizations: tuple[CombinedParameterization, ...],
    pattern_weights: dict[tuple[bool, bool, bool], float],
    within_pattern_weights: (
        dict[CombinedParameterization, float] | None
    ) = None,
) -> dict[CombinedParameterization, float]:
    grouped: dict[tuple[bool, bool, bool], list[CombinedParameterization]] = {}
    for parameterization in parameterizations:
        grouped.setdefault(_signature(parameterization), []).append(parameterization)
    unknown = set(grouped) - set(pattern_weights)
    if unknown:
        raise ValueError("pattern_weights must cover every activation pattern in the grid")
    total_pattern_weight = sum(
        require_finite_real(pattern_weights[signature], "pattern_weight")
        for signature in grouped
    )
    if total_pattern_weight <= 0.0:
        raise ValueError("pattern weights must have positive sum")

    prior: dict[CombinedParameterization, float] = {}
    for signature, members in grouped.items():
        pattern_mass = pattern_weights[signature] / total_pattern_weight
        raw_within = {
            parameterization: (
                1.0
                if within_pattern_weights is None
                else require_finite_real(
                    within_pattern_weights[parameterization],
                    "within_pattern_weight",
                )
            )
            for parameterization in members
        }
        if any(weight < 0.0 for weight in raw_within.values()):
            raise ValueError("within-pattern weights must be non-negative")
        within_total = sum(raw_within.values())
        if within_total <= 0.0:
            raise ValueError("within-pattern weights must have positive sum")
        for parameterization, weight in raw_within.items():
            prior[parameterization] = pattern_mass * weight / within_total
    return prior


def _truncated_poisson_pattern_weights(
    lambda_value: float,
) -> dict[tuple[bool, bool, bool], float]:
    poisson = require_finite_real(lambda_value, "lambda_value")
    if poisson <= 0.0:
        raise ValueError("lambda_value must be positive")
    raw = {
        k: math.exp(-poisson) * poisson**k / math.factorial(k) for k in range(4)
    }
    total = sum(raw.values())
    return {
        signature: (raw[sum(signature)] / total) / math.comb(3, sum(signature))
        for signature in _activation_signatures()
    }


def _beta_bernoulli_pattern_weights(
    alpha: float,
    beta: float,
) -> dict[tuple[bool, bool, bool], float]:
    a = require_finite_real(alpha, "alpha")
    b = require_finite_real(beta, "beta")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("alpha and beta must be positive")
    log_normalizer = _log_beta(a, b)
    return {
        signature: math.exp(
            _log_beta(a + sum(signature), b + 3 - sum(signature)) - log_normalizer
        )
        for signature in _activation_signatures()
    }


def _c4_within_weights(
    parameterizations: tuple[CombinedParameterization, ...],
) -> dict[CombinedParameterization, float]:
    weights: dict[CombinedParameterization, float] = {}
    for parameterization in parameterizations:
        weight = 1.0
        if parameterization.mutation_active:
            forward = parameterization.forward_mutation_rate > 0.0
            backward = parameterization.backward_mutation_rate > 0.0
            if forward and backward:
                weight *= 1.0 / 6.0
            else:
                weight *= 1.0 / 3.0
        weights[parameterization] = weight
    return weights


def combined_candidate_prior(
    candidate_id: str,
    *,
    grid: tuple[CombinedParameterization, ...] | None = None,
) -> dict[CombinedParameterization, float]:
    """Return one pre-registered Phase 1b prior by ID."""
    parameterizations = grid or combined_parameter_grid()
    if not parameterizations:
        raise ValueError("combined grid must not be empty")
    if candidate_id == "R0":
        return {
            parameterization: 1.0 / len(parameterizations)
            for parameterization in parameterizations
        }
    if candidate_id == "R1":
        return combined_mechanism_prior(
            grid=parameterizations, activation_probability=0.5
        )
    if candidate_id == "C1":
        return combined_mechanism_prior(
            grid=parameterizations, activation_probability=0.25
        )
    if candidate_id == "C2":
        return _prior_from_pattern_weights(
            parameterizations, _truncated_poisson_pattern_weights(1.0)
        )
    if candidate_id == "C3":
        return _prior_from_pattern_weights(
            parameterizations, _beta_bernoulli_pattern_weights(1.0, 3.0)
        )
    if candidate_id == "C4":
        return _prior_from_pattern_weights(
            parameterizations,
            _beta_bernoulli_pattern_weights(1.0, 3.0),
            _c4_within_weights(parameterizations),
        )
    raise ValueError(f"unknown or ineligible candidate prior: {candidate_id}")


def _combined_config(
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


def combined_log_likelihood(
    baseline: WrightFisherConfig,
    series: ObservationSeries,
    initial_probabilities: NDArray[np.float64],
    parameterization: CombinedParameterization,
    *,
    initial_generation: int = 0,
) -> float:
    """Log likelihood for one combined parameterization and initial state."""
    if not isinstance(baseline, WrightFisherConfig):
        raise TypeError("baseline must be a WrightFisherConfig")
    if baseline.ploidy is not Ploidy.haploid:
        raise ValueError("combined inference requires a haploid baseline")
    _ = initial_state_summary(initial_probabilities, baseline.allele_copy_count)
    matrix = combined_transition_matrix(_combined_config(baseline, parameterization))
    return forward_filter_from_distribution(
        matrix,
        series,
        initial_probabilities,
        baseline.allele_copy_count,
        initial_generation=initial_generation,
    ).log_likelihood


def _normalized_prior(
    parameterizations: tuple[CombinedParameterization, ...],
    prior: dict[CombinedParameterization, float] | None,
) -> dict[CombinedParameterization, float]:
    if prior is None:
        return {
            parameterization: 1.0 / len(parameterizations)
            for parameterization in parameterizations
        }
    if set(prior) != set(parameterizations):
        raise ValueError("prior must specify exactly the combined grid")
    normalized: dict[CombinedParameterization, float] = {}
    total = 0.0
    for parameterization in parameterizations:
        weight = require_finite_real(
            prior[parameterization], f"prior[{parameterization}]"
        )
        if weight < 0.0:
            raise ValueError("prior weights must be non-negative")
        normalized[parameterization] = weight
        total += weight
    if total <= 0.0:
        raise ValueError("prior weights must have positive sum")
    return {
        parameterization: weight / total
        for parameterization, weight in normalized.items()
    }


def combined_posterior_from_log_evidence(
    parameterizations: tuple[CombinedParameterization, ...],
    log_evidence: dict[CombinedParameterization, float],
    prior: dict[CombinedParameterization, float] | None,
    initial_state: InitialStateSummary,
) -> CombinedInferenceResult:
    """Normalize evidence with a prior without recomputing the likelihood."""
    if not parameterizations:
        raise ValueError("combined grid must not be empty")
    if len(set(parameterizations)) != len(parameterizations):
        raise ValueError("combined grid must not contain duplicate parameterizations")
    if set(log_evidence) != set(parameterizations):
        raise ValueError("log_evidence must specify exactly the combined grid")
    normalized_prior = _normalized_prior(parameterizations, prior)
    log_joint = {
        parameterization: math.log(normalized_prior[parameterization])
        + require_finite_real(
            log_evidence[parameterization], f"log_evidence[{parameterization}]"
        )
        for parameterization in parameterizations
    }
    log_marginal = logsumexp(list(log_joint.values()))
    if log_marginal == -math.inf:
        raise ValueError("all combined parameterizations have zero marginal likelihood")
    posterior = {
        parameterization: math.exp(log_joint[parameterization] - log_marginal)
        for parameterization in parameterizations
    }
    posterior_total = sum(posterior.values())
    posterior = {
        parameterization: weight / posterior_total
        for parameterization, weight in posterior.items()
    }
    entropy = -sum(
        weight * math.log(weight) for weight in posterior.values() if weight > 0.0
    )
    mechanism_probabilities = {
        "mutation": sum(
            weight
            for parameterization, weight in posterior.items()
            if parameterization.mutation_active
        ),
        "migration": sum(
            weight
            for parameterization, weight in posterior.items()
            if parameterization.migration_active
        ),
        "selection": sum(
            weight
            for parameterization, weight in posterior.items()
            if parameterization.selection_active
        ),
    }
    all_off = sum(
        weight
        for parameterization, weight in posterior.items()
        if not parameterization.mutation_active
        and not parameterization.migration_active
        and not parameterization.selection_active
    )
    return CombinedInferenceResult(
        parameterizations=tuple(parameterizations),
        log_evidence=dict(log_evidence),
        posterior=posterior,
        mechanism_probabilities=mechanism_probabilities,
        all_off_posterior=all_off,
        posterior_entropy=entropy,
        effective_parameterizations=math.exp(entropy),
        max_posterior=max(posterior.values()),
        initial_state=initial_state,
    )


def combined_model_evidence(
    baseline: WrightFisherConfig,
    series: ObservationSeries,
    initial_probabilities: NDArray[np.float64],
    *,
    grid: tuple[CombinedParameterization, ...] | None = None,
    prior: dict[CombinedParameterization, float] | None = None,
    initial_generation: int = 0,
) -> CombinedInferenceResult:
    """Normalize combined parameterization evidence and report diagnostics."""
    if not isinstance(baseline, WrightFisherConfig):
        raise TypeError("baseline must be a WrightFisherConfig")
    if baseline.ploidy is not Ploidy.haploid:
        raise ValueError("combined inference requires a haploid baseline")
    summary = initial_state_summary(initial_probabilities, baseline.allele_copy_count)
    parameterizations = grid or combined_parameter_grid()
    if not parameterizations:
        raise ValueError("combined grid must not be empty")
    if len(set(parameterizations)) != len(parameterizations):
        raise ValueError("combined grid must not contain duplicate parameterizations")
    log_evidence = {
        parameterization: combined_log_likelihood(
            baseline,
            series,
            initial_probabilities,
            parameterization,
            initial_generation=initial_generation,
        )
        for parameterization in parameterizations
    }
    return combined_posterior_from_log_evidence(
        parameterizations,
        log_evidence,
        prior,
        summary,
    )


__all__ = [
    "CombinedInferenceResult",
    "CombinedParameterization",
    "DEFAULT_COMBINED_MIGRATION_GRID",
    "DEFAULT_COMBINED_MUTATION_GRID",
    "DEFAULT_COMBINED_SELECTION_GRID",
    "combined_log_likelihood",
    "combined_mechanism_prior",
    "combined_model_evidence",
    "combined_parameter_grid",
]
