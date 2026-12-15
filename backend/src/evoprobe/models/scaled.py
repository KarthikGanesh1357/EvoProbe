"""Diffusion-scaled parameterization of the model families.

In the diffusion limit ``M -> infinity`` the dynamics depend on composite parameters,
not on raw per-generation values:

    gamma = s * M,  theta_u = u * M,  theta_v = v * M,  mu = m * M

with source frequency ``q`` left unscaled because it is already a frequency. Expressing
grids in these units keeps their meaning across population sizes: at finite ``M`` the
approximation error is O(1/M), so the same scaled grid is a better diffusion
approximation at larger ``M``.

This module only converts units. The exact Wright-Fisher kernel is unchanged.
"""

from __future__ import annotations

from enum import StrEnum

from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.models.families import (
    HYPOTHESES,
    Hypothesis,
    ParameterGrid,
    ParameterSet,
)


class ParameterScale(StrEnum):
    """Whether a grid is expressed in raw per-generation or diffusion units."""

    raw = "raw"
    diffusion = "diffusion"


DEFAULT_SCALED_SELECTION_GRID: tuple[float, ...] = (-10.0, -3.0, 3.0, 10.0)
DEFAULT_SCALED_MUTATION_GRID: tuple[tuple[float, float], ...] = (
    (1.0, 1.0),
    (2.0, 2.0),
    (1.0, 0.0),
    (0.0, 1.0),
)
DEFAULT_SCALED_MIGRATION_GRID: tuple[tuple[float, float], ...] = (
    (5.0, 0.2),
    (5.0, 0.8),
    (10.0, 0.2),
    (10.0, 0.8),
)

SCALED_GRIDS: dict[Hypothesis, ParameterGrid] = {
    Hypothesis.drift: ((),),
    Hypothesis.selection: tuple((gamma,) for gamma in DEFAULT_SCALED_SELECTION_GRID),
    Hypothesis.mutation: tuple(
        (theta_u, theta_v) for theta_u, theta_v in DEFAULT_SCALED_MUTATION_GRID
    ),
    Hypothesis.migration: tuple(
        (mu, q) for mu, q in DEFAULT_SCALED_MIGRATION_GRID
    ),
}


def _validate_m(m: int) -> int:
    value = require_integer(m, "allele_copy_count")
    if value <= 0:
        raise ValueError("allele_copy_count must be positive")
    return value


def _require_arity(parameters: ParameterSet, arity: int, hypothesis: Hypothesis) -> None:
    if len(parameters) != arity:
        raise ValueError(
            f"{hypothesis.value} expects {arity} parameter(s), got {len(parameters)}"
        )


def _probability(value: float, name: str) -> float:
    result = require_finite_real(value, name)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 inclusive, got {result}")
    return result


def _non_negative(value: float, name: str) -> float:
    result = require_finite_real(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative, got {result}")
    return result


def to_raw(hypothesis: Hypothesis, scaled_parameters: ParameterSet, m: int) -> ParameterSet:
    """Convert diffusion-unit parameters to raw per-generation parameters at ``M``."""
    m = _validate_m(m)
    match hypothesis:
        case Hypothesis.drift:
            _require_arity(scaled_parameters, 0, hypothesis)
            return ()
        case Hypothesis.selection:
            _require_arity(scaled_parameters, 1, hypothesis)
            gamma = require_finite_real(scaled_parameters[0], "scaled_selection_coefficient")
            coefficient = gamma / m
            if coefficient <= -1.0:
                raise ValueError(
                    f"scaled selection {gamma} at M={m} implies s={coefficient} <= -1"
                )
            return (coefficient,)
        case Hypothesis.mutation:
            _require_arity(scaled_parameters, 2, hypothesis)
            return tuple(
                _probability(_non_negative(rate, "scaled_mutation_rate") / m, "mutation_rate")
                for rate in scaled_parameters
            )
        case Hypothesis.migration:
            _require_arity(scaled_parameters, 2, hypothesis)
            rate = _non_negative(scaled_parameters[0], "scaled_migration_rate")
            source = _probability(scaled_parameters[1], "source_frequency")
            return (_probability(rate / m, "migration_rate"), source)
    raise ValueError(f"unknown hypothesis: {hypothesis}")


def to_scaled(hypothesis: Hypothesis, parameters: ParameterSet, m: int) -> ParameterSet:
    """Convert raw per-generation parameters to diffusion units at ``M``."""
    m = _validate_m(m)
    match hypothesis:
        case Hypothesis.drift:
            _require_arity(parameters, 0, hypothesis)
            return ()
        case Hypothesis.selection:
            _require_arity(parameters, 1, hypothesis)
            coefficient = require_finite_real(parameters[0], "selection_coefficient")
            if coefficient <= -1.0:
                raise ValueError("selection_coefficient must be greater than -1")
            return (coefficient * m,)
        case Hypothesis.mutation:
            _require_arity(parameters, 2, hypothesis)
            return tuple(_probability(rate, "mutation_rate") * m for rate in parameters)
        case Hypothesis.migration:
            _require_arity(parameters, 2, hypothesis)
            rate = _probability(parameters[0], "migration_rate")
            source = _probability(parameters[1], "source_frequency")
            return (rate * m, source)
    raise ValueError(f"unknown hypothesis: {hypothesis}")


def resolve_grids(scale: ParameterScale, m: int) -> dict[Hypothesis, ParameterGrid]:
    """Return all four family grids in the requested units for population size ``M``."""
    from evoprobe.models.families import DEFAULT_GRIDS

    if scale is ParameterScale.raw:
        return dict(DEFAULT_GRIDS)
    return {
        hypothesis: tuple(
            to_raw(hypothesis, parameters, m) for parameters in SCALED_GRIDS[hypothesis]
        )
        for hypothesis in HYPOTHESES
    }
