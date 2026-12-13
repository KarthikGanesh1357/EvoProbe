"""Single-locus haploid selection extension to the neutral Wright-Fisher baseline.

Phase 2 adds constant, frequency-independent viability selection at one locus. The neutral
model in :mod:`evoprobe.simulation.wright_fisher` remains the baseline and is recovered
exactly when ``selection_coefficient == 0``.

Fitness convention
------------------
The focal allele has relative fitness ``w_focal = 1 + s`` and the reference allele has
``w_reference = 1``. The selection coefficient ``s`` is dimensionless and measured per
generation:

- ``s > 0``: the focal allele is beneficial,
- ``s < 0``: the focal allele is deleterious,
- ``s = 0``: neutral.

Only the fitness ratio matters. Selection is haploid: each individual carries one allele
copy, so there is no dominance. Values ``s <= -1`` are rejected because the focal allele
would have zero or negative relative fitness, making the model degenerate. Mutation,
migration, frequency-dependent selection, and diploid dominance are out of scope.

Transition model
----------------
For ``X_t = i`` focal copies out of ``M``, let ``p = i / M``. Viability selection first
changes the expected frequency to

    p_s = p (1 + s) / (1 + s p),

then finite sampling adds drift:

    X_{t+1} | X_t = i ~ Binomial(M, p_s).

Thus ``E[p_{t+1} | p_t] = p_s`` and ``Var[p_{t+1} | p_t] = p_s (1 - p_s) / M``. With
``s = 0``, ``p_s = p`` and the neutral transition kernel is reproduced exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.seeding import StreamLabel, make_rng
from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.simulation.wright_fisher import Ploidy, WrightFisherConfig


@dataclass(frozen=True, slots=True)
class SelectionConfig:
    """Configuration for the haploid selection extension.

    ``baseline`` supplies the population size and requires an explicitly haploid
    :class:`~evoprobe.simulation.wright_fisher.WrightFisherConfig`. The
    ``selection_coefficient`` is the relative fitness advantage ``s`` of the focal allele,
    with ``w_focal = 1 + s`` and ``w_reference = 1``.
    """

    baseline: WrightFisherConfig
    selection_coefficient: float

    def __post_init__(self) -> None:
        if not isinstance(self.baseline, WrightFisherConfig):
            raise TypeError(
                "baseline must be a WrightFisherConfig, got "
                f"{type(self.baseline).__name__}"
            )
        if self.baseline.ploidy is not Ploidy.haploid:
            raise ValueError(
                "Phase 2 selection is haploid-only; baseline ploidy must be haploid"
            )
        coefficient = require_finite_real(
            self.selection_coefficient, "selection_coefficient"
        )
        if coefficient <= -1.0:
            raise ValueError("selection_coefficient must be greater than -1")
        object.__setattr__(self, "selection_coefficient", coefficient)

    @classmethod
    def haploid(
        cls, population_size: int, selection_coefficient: float
    ) -> SelectionConfig:
        return cls(
            baseline=WrightFisherConfig.haploid(population_size),
            selection_coefficient=selection_coefficient,
        )

    @property
    def allele_copy_count(self) -> int:
        """Number of allele copies resampled each generation (M = N for haploid)."""
        return self.baseline.allele_copy_count

    @property
    def focal_relative_fitness(self) -> float:
        """Relative fitness of the focal allele, ``1 + s``."""
        return 1.0 + self.selection_coefficient


def _validate_copy_count(config: SelectionConfig, copies: int, name: str) -> int:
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


def _post_selection_frequency(p: float, selection_coefficient: float) -> float:
    return p * (1.0 + selection_coefficient) / (1.0 + selection_coefficient * p)


def selected_frequency(p: float, selection_coefficient: float) -> float:
    """Return the focal allele frequency after selection: p_s = p(1+s) / (1+sp).

    This is the deterministic selection step applied to frequency ``p`` with selection
    coefficient ``s``. It is the same computation as ``_post_selection_frequency``
    but exported for use by the combined kernel.
    """
    return p * (1.0 + selection_coefficient) / (1.0 + selection_coefficient * p)


def post_selection_frequency(config: SelectionConfig, copies: int) -> float:
    """Deterministic focal frequency after selection and before drift.

    This is ``p_s = p(1+s) / (1+sp)`` with ``p = copies / M``. It is the conditional
    expected frequency of the next generation, not the realized frequency after drift.
    """
    copies = _validate_copy_count(config, copies, "copies")
    p = copies / config.allele_copy_count
    return _post_selection_frequency(p, config.selection_coefficient)


def selection_transition_probability(
    config: SelectionConfig,
    from_copies: int,
    to_copies: int,
) -> float:
    """Exact one-generation selection-plus-drift transition probability."""
    from_copies = _validate_copy_count(config, from_copies, "from_copies")
    to_copies = _validate_copy_count(config, to_copies, "to_copies")
    m = config.allele_copy_count
    p_selected = _post_selection_frequency(
        from_copies / m, config.selection_coefficient
    )
    return (
        math.comb(m, to_copies)
        * p_selected**to_copies
        * (1.0 - p_selected) ** (m - to_copies)
    )


def selection_transition_matrix(
    config: SelectionConfig,
) -> NDArray[np.float64]:
    """Full (M+1) x (M+1) selection-plus-drift matrix.

    Row ``i`` gives the distribution of ``X_{t+1}`` given ``X_t = i``. This is an O(M^2)
    diagnostic tool for small populations; the simulator samples the binomial directly.
    """
    m = config.allele_copy_count
    s = config.selection_coefficient
    matrix = np.empty((m + 1, m + 1), dtype=np.float64)
    for i in range(m + 1):
        p_selected = _post_selection_frequency(i / m, s)
        for j in range(m + 1):
            matrix[i, j] = (
                math.comb(m, j)
                * p_selected**j
                * (1.0 - p_selected) ** (m - j)
            )
    return matrix


def simulate_selection(
    config: SelectionConfig,
    initial_copies: int,
    generations: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Simulate selection followed by drift, returning copy counts of length t + 1."""
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    generations = _validate_generations(generations)
    m = config.allele_copy_count
    s = config.selection_coefficient
    trajectory = np.empty(generations + 1, dtype=np.int64)
    trajectory[0] = initial_copies
    current = initial_copies
    for t in range(1, generations + 1):
        p_selected = _post_selection_frequency(current / m, s)
        current = int(rng.binomial(m, p_selected))
        trajectory[t] = current
    return trajectory


def simulate_selection_seeded(
    config: SelectionConfig,
    initial_copies: int,
    generations: int,
    *,
    seed: int,
    stream: tuple[StreamLabel, ...] = ("simulation", "selection"),
) -> NDArray[np.int64]:
    """Simulate selection from an explicit seed and named stream."""
    return simulate_selection(
        config,
        initial_copies,
        generations,
        make_rng(seed, *stream),
    )
