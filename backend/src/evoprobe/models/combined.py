"""Combined-mechanism kernel: mutation -> migration -> selection -> drift.

The operator order is a model assumption (documented in
``research/methodology/combined_mechanism_model.md``), not an estimable quantity. Drift is
always the final binomial resampling step; mutation, migration and selection are switched
off by setting their parameters to zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.validation import require_finite_real, require_integer


@dataclass(frozen=True, slots=True)
class CombinedParameters:
    """One point in the combined-mechanism parameter space."""

    selection_coefficient: float = 0.0
    forward_mutation_rate: float = 0.0
    backward_mutation_rate: float = 0.0
    migration_rate: float = 0.0
    source_frequency: float = 0.0

    def __post_init__(self) -> None:
        coefficient = require_finite_real(self.selection_coefficient, "selection_coefficient")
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
                raise ValueError(f"{name} must be between 0 and 1 inclusive, got {value}")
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

    def activation_signature(self) -> tuple[bool, bool, bool]:
        """Whether (mutation, migration, selection) are active; drift is always on."""
        return (self.mutation_active, self.migration_active, self.selection_active)


DEFAULT_COMBINED_SELECTION_GRID: tuple[float, ...] = (-0.03, -0.01, 0.0, 0.01, 0.03)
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


def combined_parameter_grid(
    selection_grid: tuple[float, ...] = DEFAULT_COMBINED_SELECTION_GRID,
    mutation_grid: tuple[tuple[float, float], ...] = DEFAULT_COMBINED_MUTATION_GRID,
    migration_grid: tuple[tuple[float, float], ...] = DEFAULT_COMBINED_MIGRATION_GRID,
) -> tuple[CombinedParameters, ...]:
    """Cartesian product in fixed order: selection, then mutation, then migration."""
    if not selection_grid or not mutation_grid or not migration_grid:
        raise ValueError("combined grids must not be empty")
    return tuple(
        CombinedParameters(
            selection_coefficient=selection,
            forward_mutation_rate=forward,
            backward_mutation_rate=backward,
            migration_rate=migration,
            source_frequency=source,
        )
        for selection in selection_grid
        for forward, backward in mutation_grid
        for migration, source in migration_grid
    )


def combined_expected_frequency(p: float, parameters: CombinedParameters) -> float:
    """Pre-drift focal frequency after the documented operator order."""
    p = require_finite_real(p, "p")
    if p < 0.0 or p > 1.0:
        raise ValueError(f"p must be between 0 and 1 inclusive, got {p}")
    p_mut = p * (1.0 - parameters.backward_mutation_rate) + (
        1.0 - p
    ) * parameters.forward_mutation_rate
    p_mig = (1.0 - parameters.migration_rate) * p_mut + (
        parameters.migration_rate * parameters.source_frequency
    )
    return p_mig * (1.0 + parameters.selection_coefficient) / (
        1.0 + parameters.selection_coefficient * p_mig
    )


def combined_transition_matrix(m: int, parameters: CombinedParameters) -> NDArray[np.float64]:
    """Exact ``(M+1) x (M+1)`` combined kernel; row ``i`` is the law of ``X_{t+1} | X_t = i``."""
    m = require_integer(m, "allele_copy_count")
    if m <= 0:
        raise ValueError("allele_copy_count must be positive")
    matrix = np.empty((m + 1, m + 1), dtype=np.float64)
    for i in range(m + 1):
        p = combined_expected_frequency(i / m, parameters)
        for j in range(m + 1):
            matrix[i, j] = math.comb(m, j) * p**j * (1.0 - p) ** (m - j)
    return matrix
