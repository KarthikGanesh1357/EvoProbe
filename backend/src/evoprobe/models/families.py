"""The four competing model families and their fixed parameter grids.

The grids, parameter names, and equal within-family weights are part of the scientific
contract: they are fixed before any outcome is inspected and must never be chosen from
observed data.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TypeAlias

ParameterSet: TypeAlias = tuple[float, ...]
ParameterGrid: TypeAlias = tuple[ParameterSet, ...]


class Hypothesis(StrEnum):
    """Standalone evolutionary model families compared by inference."""

    drift = "drift"
    selection = "selection"
    mutation = "mutation"
    migration = "migration"


HYPOTHESES: tuple[Hypothesis, ...] = (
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

PARAMETER_NAMES: dict[Hypothesis, tuple[str, ...]] = {
    Hypothesis.drift: (),
    Hypothesis.selection: ("selection_coefficient",),
    Hypothesis.mutation: ("forward_mutation_rate", "backward_mutation_rate"),
    Hypothesis.migration: ("migration_rate", "source_frequency"),
}

DEFAULT_GRIDS: dict[Hypothesis, ParameterGrid] = {
    Hypothesis.drift: ((),),
    Hypothesis.selection: tuple((s,) for s in DEFAULT_SELECTION_GRID),
    Hypothesis.mutation: tuple((u, v) for u, v in DEFAULT_MUTATION_GRID),
    Hypothesis.migration: tuple((m, q) for m, q in DEFAULT_MIGRATION_GRID),
}
