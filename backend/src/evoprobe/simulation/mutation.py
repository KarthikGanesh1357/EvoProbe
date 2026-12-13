"""Single-locus haploid mutation extension to the neutral Wright-Fisher baseline.

Phase 3 adds two-allele forward and backward mutation to the neutral single-locus model.
The neutral baseline in :mod:`evoprobe.simulation.wright_fisher` remains unchanged and is
recovered exactly when ``forward_mutation_rate == 0`` and ``backward_mutation_rate == 0``.

Mutation convention
-------------------
The model has one focal allele and one reference class (all non-focal alleles collapsed).
Per generation, before finite population sampling:

- ``u`` is the forward mutation probability: reference -> focal.
- ``v`` is the backward mutation probability: focal -> reference.

For focal frequency ``p = X_t / M``,

    p_mut = p (1 - v) + (1 - p) u = u + p (1 - u - v),

and finite sampling adds drift:

    X_{t+1} | X_t ~ Binomial(M, p_mut).

Thus ``E[p_{t+1} | p_t] = p_mut`` and ``Var[p_{t+1} | p_t] = p_mut (1 - p_mut) / M``.
With ``u = v = 0``, ``p_mut = p`` and the neutral transition kernel is reproduced exactly.

This is a two-allele model with recurrent mutation. It does not model an infinite-sites
process, new-allele identity, or standing genetic variation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.seeding import StreamLabel, make_rng
from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.simulation.wright_fisher import Ploidy, WrightFisherConfig


def _validate_mutation_rate(value: object, name: str) -> float:
    rate = require_finite_real(value, name)
    if rate < 0.0 or rate > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 inclusive, got {rate}")
    return rate


@dataclass(frozen=True, slots=True)
class MutationConfig:
    """Configuration for the haploid two-allele mutation extension.

    ``baseline`` supplies the population size and requires an explicitly haploid
    :class:`~evoprobe.simulation.wright_fisher.WrightFisherConfig`.
    ``forward_mutation_rate`` is ``u`` (reference -> focal) and
    ``backward_mutation_rate`` is ``v`` (focal -> reference), both per generation.
    """

    baseline: WrightFisherConfig
    forward_mutation_rate: float
    backward_mutation_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.baseline, WrightFisherConfig):
            raise TypeError(
                "baseline must be a WrightFisherConfig, got "
                f"{type(self.baseline).__name__}"
            )
        if self.baseline.ploidy is not Ploidy.haploid:
            raise ValueError(
                "Phase 3 mutation is haploid-only; baseline ploidy must be haploid"
            )
        u = _validate_mutation_rate(self.forward_mutation_rate, "forward_mutation_rate")
        v = _validate_mutation_rate(
            self.backward_mutation_rate, "backward_mutation_rate"
        )
        object.__setattr__(self, "forward_mutation_rate", u)
        object.__setattr__(self, "backward_mutation_rate", v)

    @classmethod
    def haploid(
        cls,
        population_size: int,
        forward_mutation_rate: float,
        backward_mutation_rate: float,
    ) -> MutationConfig:
        return cls(
            baseline=WrightFisherConfig.haploid(population_size),
            forward_mutation_rate=forward_mutation_rate,
            backward_mutation_rate=backward_mutation_rate,
        )

    @property
    def allele_copy_count(self) -> int:
        """Number of allele copies resampled each generation (M = N for haploid)."""
        return self.baseline.allele_copy_count

    @property
    def mutation_equilibrium_frequency(self) -> float | None:
        """Deterministic two-allele equilibrium frequency u/(u+v), if defined."""
        total = self.forward_mutation_rate + self.backward_mutation_rate
        if total == 0.0:
            return None
        return self.forward_mutation_rate / total


def _validate_copy_count(config: MutationConfig, copies: int, name: str) -> int:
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


def _post_mutation_frequency(p: float, u: float, v: float) -> float:
    return p * (1.0 - v) + (1.0 - p) * u


def mutated_frequency(p: float, u: float, v: float) -> float:
    """Return the focal allele frequency after mutation: p_mut = p(1-v) + (1-p)u.

    This is the deterministic mutation step applied to frequency ``p`` with forward
    mutation rate ``u`` and backward mutation rate ``v``. It is the same computation as
    ``_post_mutation_frequency`` but exported for use by the combined kernel.
    """
    return p * (1.0 - v) + (1.0 - p) * u


def post_mutation_frequency(config: MutationConfig, copies: int) -> float:
    """Deterministic focal frequency after mutation and before drift.

    This is ``p_mut = p(1-v) + (1-p)u`` with ``p = copies / M``. It is the conditional
    expected frequency of the next generation, not the realized frequency after drift.
    """
    copies = _validate_copy_count(config, copies, "copies")
    p = copies / config.allele_copy_count
    return _post_mutation_frequency(
        p, config.forward_mutation_rate, config.backward_mutation_rate
    )


def mutation_transition_probability(
    config: MutationConfig,
    from_copies: int,
    to_copies: int,
) -> float:
    """Exact one-generation mutation-plus-drift transition probability."""
    from_copies = _validate_copy_count(config, from_copies, "from_copies")
    to_copies = _validate_copy_count(config, to_copies, "to_copies")
    m = config.allele_copy_count
    p_mut = _post_mutation_frequency(
        from_copies / m,
        config.forward_mutation_rate,
        config.backward_mutation_rate,
    )
    return math.comb(m, to_copies) * p_mut**to_copies * (1.0 - p_mut) ** (m - to_copies)


def mutation_transition_matrix(config: MutationConfig) -> NDArray[np.float64]:
    """Full (M+1) x (M+1) mutation-plus-drift matrix.

    Row ``i`` gives the distribution of ``X_{t+1}`` given ``X_t = i``. This is an O(M^2)
    diagnostic tool for small populations; the simulator samples the binomial directly.
    """
    m = config.allele_copy_count
    u = config.forward_mutation_rate
    v = config.backward_mutation_rate
    matrix = np.empty((m + 1, m + 1), dtype=np.float64)
    for i in range(m + 1):
        p_mut = _post_mutation_frequency(i / m, u, v)
        for j in range(m + 1):
            matrix[i, j] = (
                math.comb(m, j) * p_mut**j * (1.0 - p_mut) ** (m - j)
            )
    return matrix


def simulate_mutation(
    config: MutationConfig,
    initial_copies: int,
    generations: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Simulate mutation followed by drift, returning copy counts of length t + 1."""
    initial_copies = _validate_copy_count(config, initial_copies, "initial_copies")
    generations = _validate_generations(generations)
    m = config.allele_copy_count
    u = config.forward_mutation_rate
    v = config.backward_mutation_rate
    trajectory = np.empty(generations + 1, dtype=np.int64)
    trajectory[0] = initial_copies
    current = initial_copies
    for t in range(1, generations + 1):
        p_mut = _post_mutation_frequency(current / m, u, v)
        current = int(rng.binomial(m, p_mut))
        trajectory[t] = current
    return trajectory


def simulate_mutation_seeded(
    config: MutationConfig,
    initial_copies: int,
    generations: int,
    *,
    seed: int,
    stream: tuple[StreamLabel, ...] = ("simulation", "mutation"),
) -> NDArray[np.int64]:
    """Simulate mutation from an explicit seed and named stream."""
    return simulate_mutation(
        config,
        initial_copies,
        generations,
        make_rng(seed, *stream),
    )
