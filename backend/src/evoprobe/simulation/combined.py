"""Unified combined-mechanism transition kernel and simulator.

The operator order is fixed and shared by simulation, inference and adaptive-sampling
prediction:

    mutation -> migration -> selection -> drift

Standing variation is not a transition operator; it is represented by an initial-state
distribution at the start of the analysis window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.seeding import StreamLabel, make_rng
from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.simulation.migration import migrated_frequency
from evoprobe.simulation.mutation import mutated_frequency
from evoprobe.simulation.selection import selected_frequency
from evoprobe.simulation.wright_fisher import Ploidy, WrightFisherConfig


@dataclass(frozen=True, slots=True)
class CombinedConfig:
    """Parameters for the unified haploid combined-mechanism model.

    A mechanism is disabled by setting its neutral value: ``u = v = 0`` for mutation,
    ``m = 0`` for migration, and ``s = 0`` for selection. Drift is always present as the
    final finite-population binomial resampling step.
    """

    baseline: WrightFisherConfig
    selection_coefficient: float = 0.0
    forward_mutation_rate: float = 0.0
    backward_mutation_rate: float = 0.0
    migration_rate: float = 0.0
    source_frequency: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.baseline, WrightFisherConfig):
            raise TypeError("baseline must be a WrightFisherConfig")
        if self.baseline.ploidy is not Ploidy.haploid:
            raise ValueError("combined model is haploid-only; baseline ploidy must be haploid")
        coefficient = require_finite_real(
            self.selection_coefficient, "selection_coefficient"
        )
        if coefficient <= -1.0:
            raise ValueError("selection_coefficient must be greater than -1")
        u = _unit_interval(self.forward_mutation_rate, "forward_mutation_rate")
        v = _unit_interval(self.backward_mutation_rate, "backward_mutation_rate")
        m = _unit_interval(self.migration_rate, "migration_rate")
        q = _unit_interval(self.source_frequency, "source_frequency")
        object.__setattr__(self, "selection_coefficient", coefficient)
        object.__setattr__(self, "forward_mutation_rate", u)
        object.__setattr__(self, "backward_mutation_rate", v)
        object.__setattr__(self, "migration_rate", m)
        object.__setattr__(self, "source_frequency", q)

    @classmethod
    def haploid(
        cls,
        population_size: int,
        *,
        selection_coefficient: float = 0.0,
        forward_mutation_rate: float = 0.0,
        backward_mutation_rate: float = 0.0,
        migration_rate: float = 0.0,
        source_frequency: float = 0.0,
    ) -> CombinedConfig:
        return cls(
            baseline=WrightFisherConfig.haploid(population_size),
            selection_coefficient=selection_coefficient,
            forward_mutation_rate=forward_mutation_rate,
            backward_mutation_rate=backward_mutation_rate,
            migration_rate=migration_rate,
            source_frequency=source_frequency,
        )

    @property
    def allele_copy_count(self) -> int:
        return self.baseline.allele_copy_count

    @property
    def mutation_active(self) -> bool:
        return self.forward_mutation_rate > 0.0 or self.backward_mutation_rate > 0.0

    @property
    def migration_active(self) -> bool:
        return self.migration_rate > 0.0

    @property
    def selection_active(self) -> bool:
        return self.selection_coefficient != 0.0


def _unit_interval(value: object, name: str) -> float:
    result = require_finite_real(value, name)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 inclusive, got {result}")
    return result


def combined_post_operator_frequency(
    p: float,
    *,
    selection_coefficient: float,
    forward_mutation_rate: float,
    backward_mutation_rate: float,
    migration_rate: float,
    source_frequency: float,
) -> float:
    """Apply mutation, migration and selection in the documented order."""
    p_mut = mutated_frequency(p, forward_mutation_rate, backward_mutation_rate)
    p_mig = migrated_frequency(p_mut, migration_rate, source_frequency)
    return selected_frequency(p_mig, selection_coefficient)


def post_combined_frequency(config: CombinedConfig, copies: int) -> float:
    """Return the pre-drift focal frequency for one latent copy count."""
    value = _validate_copy_count(config, copies, "copies")
    return combined_post_operator_frequency(
        value / config.allele_copy_count,
        selection_coefficient=config.selection_coefficient,
        forward_mutation_rate=config.forward_mutation_rate,
        backward_mutation_rate=config.backward_mutation_rate,
        migration_rate=config.migration_rate,
        source_frequency=config.source_frequency,
    )


def combined_transition_probability(
    config: CombinedConfig,
    from_copies: int,
    to_copies: int,
) -> float:
    """Exact one-generation combined transition probability."""
    from_copies = _validate_copy_count(config, from_copies, "from_copies")
    to_copies = _validate_copy_count(config, to_copies, "to_copies")
    m = config.allele_copy_count
    p_combined = post_combined_frequency(config, from_copies)
    return (
        math.comb(m, to_copies)
        * p_combined**to_copies
        * (1.0 - p_combined) ** (m - to_copies)
    )


def combined_transition_matrix(config: CombinedConfig) -> NDArray[np.float64]:
    """Full ``(M+1) x (M+1)`` combined mutation-migration-selection-drift matrix."""
    m = config.allele_copy_count
    matrix = np.empty((m + 1, m + 1), dtype=np.float64)
    for i in range(m + 1):
        p_combined = post_combined_frequency(config, i)
        for j in range(m + 1):
            matrix[i, j] = (
                math.comb(m, j)
                * p_combined**j
                * (1.0 - p_combined) ** (m - j)
            )
    return matrix


def simulate_combined(
    config: CombinedConfig,
    initial_copies: int,
    generations: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Simulate the combined kernel, returning copy counts of length ``generations + 1``."""
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    generations = _validate_generations(generations)
    m = config.allele_copy_count
    trajectory = np.empty(generations + 1, dtype=np.int64)
    trajectory[0] = initial_copies
    current = initial_copies
    for t in range(1, generations + 1):
        p_combined = post_combined_frequency(config, current)
        current = int(rng.binomial(m, p_combined))
        trajectory[t] = current
    return trajectory


def simulate_combined_seeded(
    config: CombinedConfig,
    initial_copies: int,
    generations: int,
    *,
    seed: int,
    stream: tuple[StreamLabel, ...] = ("simulation", "combined"),
) -> NDArray[np.int64]:
    """Simulate the combined kernel from an explicit seed and named stream."""
    return simulate_combined(
        config,
        initial_copies,
        generations,
        make_rng(seed, *stream),
    )


def _validate_copy_count(config: CombinedConfig, copies: int, name: str) -> int:
    value = require_integer(copies, name)
    limit = config.allele_copy_count
    if value < 0 or value > limit:
        raise ValueError(f"{name} must be between 0 and {limit} inclusive, got {value}")
    return value


def _validate_generations(generations: int) -> int:
    value = require_integer(generations, "generations")
    if value < 0:
        raise ValueError("generations must be non-negative")
    return value


__all__ = [
    "CombinedConfig",
    "combined_post_operator_frequency",
    "combined_transition_matrix",
    "combined_transition_probability",
    "post_combined_frequency",
    "simulate_combined",
    "simulate_combined_seeded",
]
