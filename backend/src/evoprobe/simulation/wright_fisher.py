"""Single-locus neutral Wright-Fisher drift baseline.

Model convention
----------------
We model the number of copies of one focal allele in a closed population with
non-overlapping generations. The resampling unit is an *allele copy*, not an individual:

    allele_copy_count M = population_size N * ploidy

- ``Ploidy.haploid`` (M = N): one copy per individual.
- ``Ploidy.diploid`` (M = 2N): two copies per individual.

E. coli, the provisional organism, is treated as haploid (M = N) as an explicit modelling
convention. That is not a software default: ``ploidy`` is a **required** field, so the
model never silently assumes diploidy. For an ideal Wright-Fisher model the
variance-effective population size in copy units is ``Ne = M`` because the one-generation
variance of the focal allele frequency is ``p(1-p)/M``. For diploid individuals the
commonly cited Ne in *individual* units is ``M/2``.

Let ``X_t`` be the number of focal allele copies at generation ``t`` and
``p_t = X_t / M``. Then

    X_{t+1} | X_t ~ Binomial(M, p_t)

which gives the neutral expectations

    E[p_{t+1} | p_t] = p_t                          (martingale)
    Var[p_{t+1} | p_t] = p_t (1 - p_t) / M
    Var[p_t] = p_0 (1 - p_0) (1 - (1 - 1/M)^t)
    P(fixation) = p_0

States 0 and M are absorbing. There is no mutation, selection, or migration here; those
are separate, later extensions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.seeding import StreamLabel, make_rng
from evoprobe.core.validation import require_integer


class Ploidy(IntEnum):
    """Number of allele copies per individual."""

    haploid = 1
    diploid = 2


@dataclass(frozen=True, slots=True)
class WrightFisherConfig:
    """Parameters of an ideal single-locus neutral Wright-Fisher population.

    ``ploidy`` has no default on purpose: callers must state the convention explicitly.
    """

    population_size: int
    ploidy: Ploidy

    def __post_init__(self) -> None:
        population_size = require_integer(self.population_size, "population_size")
        if population_size <= 0:
            raise ValueError("population_size must be a positive integer")
        if not isinstance(self.ploidy, Ploidy):
            raise ValueError("ploidy must be a Ploidy value (haploid=1 or diploid=2)")
        object.__setattr__(self, "population_size", population_size)

    @property
    def allele_copy_count(self) -> int:
        """Number of allele copies resampled each generation (M = N * ploidy)."""
        return self.population_size * int(self.ploidy)

    @property
    def effective_population_size(self) -> int:
        """Variance-effective size in allele-copy units for the ideal WF model (Ne = M).

        The one-generation frequency variance is ``p(1-p)/Ne``. For diploid individuals
        the commonly cited Ne in individual units is ``Ne / 2``.
        """
        return self.allele_copy_count

    @classmethod
    def haploid(cls, population_size: int) -> WrightFisherConfig:
        return cls(population_size=population_size, ploidy=Ploidy.haploid)

    @classmethod
    def diploid(cls, population_size: int) -> WrightFisherConfig:
        return cls(population_size=population_size, ploidy=Ploidy.diploid)


def _validate_copy_count(config: WrightFisherConfig, copies: int, name: str) -> int:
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


def frequency(config: WrightFisherConfig, copies: int) -> float:
    """Convert an allele-copy count to a frequency in [0, 1]."""
    copies = _validate_copy_count(config, copies, "copies")
    return copies / config.allele_copy_count


def transition_probability(
    config: WrightFisherConfig,
    from_copies: int,
    to_copies: int,
) -> float:
    """Exact one-generation transition probability under binomial resampling.

    Intended for small populations where an explicit transition matrix is diagnostic.
    The simulation path samples directly from the binomial instead, which is more
    numerically robust for large M.
    """
    from_copies = _validate_copy_count(config, from_copies, "from_copies")
    to_copies = _validate_copy_count(config, to_copies, "to_copies")
    m = config.allele_copy_count
    p = from_copies / m
    return math.comb(m, to_copies) * (p**to_copies) * ((1.0 - p) ** (m - to_copies))


def transition_matrix(config: WrightFisherConfig) -> NDArray[np.float64]:
    """Full (M+1) x (M+1) transition matrix; row i is the distribution of X_{t+1} | X_t=i.

    This is O(M^2) and can underflow for very large M, so it is a diagnostic tool rather
    than the simulation mechanism.
    """
    m = config.allele_copy_count
    matrix = np.empty((m + 1, m + 1), dtype=np.float64)
    for i in range(m + 1):
        p = i / m
        for j in range(m + 1):
            matrix[i, j] = math.comb(m, j) * (p**j) * ((1.0 - p) ** (m - j))
    return matrix


def expected_frequency(config: WrightFisherConfig, initial_copies: int) -> float:
    """Expected focal allele frequency at any future generation (martingale): p_0."""
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    return initial_copies / config.allele_copy_count


def variance_after_generations(
    config: WrightFisherConfig,
    initial_copies: int,
    generations: int,
) -> float:
    """Analytic neutral variance of the focal frequency after ``generations``.

    Var[p_t] = p_0 (1 - p_0) (1 - (1 - 1/M)^t)
    """
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    generations = _validate_generations(generations)
    m = config.allele_copy_count
    p0 = initial_copies / m
    return p0 * (1.0 - p0) * (1.0 - (1.0 - 1.0 / m) ** generations)


def fixation_probability(config: WrightFisherConfig, initial_copies: int) -> float:
    """Probability the focal allele eventually fixes under neutral drift: p_0."""
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    return initial_copies / config.allele_copy_count


def simulate_drift(
    config: WrightFisherConfig,
    initial_copies: int,
    generations: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Simulate neutral drift, returning copy counts of length ``generations + 1``."""
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    generations = _validate_generations(generations)
    m = config.allele_copy_count
    trajectory = np.empty(generations + 1, dtype=np.int64)
    trajectory[0] = initial_copies
    current = initial_copies
    for t in range(1, generations + 1):
        current = int(rng.binomial(m, current / m))
        trajectory[t] = current
    return trajectory


def simulate_drift_seeded(
    config: WrightFisherConfig,
    initial_copies: int,
    generations: int,
    *,
    seed: int,
    stream: tuple[StreamLabel, ...] = ("simulation", "wright_fisher"),
) -> NDArray[np.int64]:
    """Simulate neutral drift from an explicit seed and named stream for reproducibility."""
    return simulate_drift(
        config,
        initial_copies,
        generations,
        make_rng(seed, *stream),
    )
