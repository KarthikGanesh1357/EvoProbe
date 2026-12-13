"""Single-locus haploid migration extension to the neutral Wright-Fisher baseline.

Phase 4 adds one-way gene flow from a fixed external source population into a focal
haploid population. The neutral baseline in :mod:`evoprobe.simulation.wright_fisher`
remains unchanged and is recovered exactly when ``migration_rate == 0``.

Migration convention
--------------------
The focal population has ``M`` haploid allele copies with focal-allele frequency
``p = X_t / M``. An external source population has fixed focal-allele frequency ``q``.
Per generation, before finite population sampling, a fraction ``m`` of the focal gene pool
is replaced by source alleles:

    p_mig = (1 - m) * p + m * q.

Then finite sampling adds drift:

    X_{t+1} | X_t ~ Binomial(M, p_mig).

Thus ``E[p_{t+1} | p_t] = p_mig`` and ``Var[p_{t+1} | p_t] = p_mig (1 - p_mig) / M``.
With ``m = 0``, ``p_mig = p`` and the neutral transition kernel is reproduced exactly.
This is a simplified allele-pool gene-flow model; it does not represent explicit
horizontal gene transfer, plasmid transfer, recombination, or mobile genetic elements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.seeding import StreamLabel, make_rng
from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.simulation.wright_fisher import Ploidy, WrightFisherConfig


def _validate_unit_interval(value: object, name: str) -> float:
    result = require_finite_real(value, name)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 inclusive, got {result}")
    return result


@dataclass(frozen=True, slots=True)
class MigrationConfig:
    """Configuration for the haploid migration extension.

    ``baseline`` supplies the population size and requires an explicitly haploid
    :class:`~evoprobe.simulation.wright_fisher.WrightFisherConfig`.
    ``migration_rate`` is ``m`` (gene-flow fraction) and ``source_frequency`` is ``q``
    (fixed focal-allele frequency in the external source), both in ``[0, 1]``.
    """

    baseline: WrightFisherConfig
    migration_rate: float
    source_frequency: float

    def __post_init__(self) -> None:
        if not isinstance(self.baseline, WrightFisherConfig):
            raise TypeError(
                "baseline must be a WrightFisherConfig, got "
                f"{type(self.baseline).__name__}"
            )
        if self.baseline.ploidy is not Ploidy.haploid:
            raise ValueError(
                "Phase 4 migration is haploid-only; baseline ploidy must be haploid"
            )
        m = _validate_unit_interval(self.migration_rate, "migration_rate")
        q = _validate_unit_interval(self.source_frequency, "source_frequency")
        object.__setattr__(self, "migration_rate", m)
        object.__setattr__(self, "source_frequency", q)

    @classmethod
    def haploid(
        cls, population_size: int, migration_rate: float, source_frequency: float
    ) -> MigrationConfig:
        return cls(
            baseline=WrightFisherConfig.haploid(population_size),
            migration_rate=migration_rate,
            source_frequency=source_frequency,
        )

    @property
    def allele_copy_count(self) -> int:
        """Number of allele copies resampled each generation (M = N for haploid)."""
        return self.baseline.allele_copy_count


def _validate_copy_count(config: MigrationConfig, copies: int, name: str) -> int:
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


def _post_migration_frequency(p: float, m: float, q: float) -> float:
    return (1.0 - m) * p + m * q


def migrated_frequency(p: float, m: float, q: float) -> float:
    """Return the focal allele frequency after migration: p_mig = (1-m)p + m*q.

    This is the deterministic migration step applied to frequency ``p`` with migration
    rate ``m`` and source frequency ``q``. It is the same computation as
    ``_post_migration_frequency`` but exported for use by the combined kernel.
    """
    return (1.0 - m) * p + m * q


def post_migration_frequency(config: MigrationConfig, copies: int) -> float:
    """Deterministic focal frequency after migration and before drift.

    This is ``p_mig = (1-m)p + m*q`` with ``p = copies / M``. It is the conditional
    expected frequency of the next generation, not the realized frequency after drift.
    """
    copies = _validate_copy_count(config, copies, "copies")
    p = copies / config.allele_copy_count
    return _post_migration_frequency(p, config.migration_rate, config.source_frequency)


def migration_transition_probability(
    config: MigrationConfig,
    from_copies: int,
    to_copies: int,
) -> float:
    """Exact one-generation migration-plus-drift transition probability."""
    from_copies = _validate_copy_count(config, from_copies, "from_copies")
    to_copies = _validate_copy_count(config, to_copies, "to_copies")
    m_count = config.allele_copy_count
    p_mig = _post_migration_frequency(
        from_copies / m_count, config.migration_rate, config.source_frequency
    )
    return (
        math.comb(m_count, to_copies)
        * p_mig**to_copies
        * (1.0 - p_mig) ** (m_count - to_copies)
    )


def migration_transition_matrix(config: MigrationConfig) -> NDArray[np.float64]:
    """Full (M+1) x (M+1) migration-plus-drift matrix.

    Row ``i`` gives the distribution of ``X_{t+1}`` given ``X_t = i``. This is an O(M^2)
    diagnostic tool for small populations; the simulator samples the binomial directly.
    """
    m_count = config.allele_copy_count
    m = config.migration_rate
    q = config.source_frequency
    matrix = np.empty((m_count + 1, m_count + 1), dtype=np.float64)
    for i in range(m_count + 1):
        p_mig = _post_migration_frequency(i / m_count, m, q)
        for j in range(m_count + 1):
            matrix[i, j] = (
                math.comb(m_count, j)
                * p_mig**j
                * (1.0 - p_mig) ** (m_count - j)
            )
    return matrix


def simulate_migration(
    config: MigrationConfig,
    initial_copies: int,
    generations: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Simulate migration followed by drift, returning copy counts of length t + 1."""
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    generations = _validate_generations(generations)
    m_count = config.allele_copy_count
    m = config.migration_rate
    q = config.source_frequency
    trajectory = np.empty(generations + 1, dtype=np.int64)
    trajectory[0] = initial_copies
    current = initial_copies
    for t in range(1, generations + 1):
        p_mig = _post_migration_frequency(current / m_count, m, q)
        current = int(rng.binomial(m_count, p_mig))
        trajectory[t] = current
    return trajectory


def simulate_migration_seeded(
    config: MigrationConfig,
    initial_copies: int,
    generations: int,
    *,
    seed: int,
    stream: tuple[StreamLabel, ...] = ("simulation", "migration"),
) -> NDArray[np.int64]:
    """Simulate migration from an explicit seed and named stream."""
    return simulate_migration(
        config,
        initial_copies,
        generations,
        make_rng(seed, *stream),
    )
