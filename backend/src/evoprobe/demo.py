"""Synthetic surveillance demonstration orchestration.

This module is the only science-facing glue for the MVP endpoint. It generates a seeded
synthetic population trajectory, draws binomial observations from that latent trajectory,
runs fixed-grid Bayesian model comparison, and computes exact EIG for future sampling.
Inference never receives the generating configuration and therefore cannot privilege it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from evoprobe import __version__
from evoprobe.adaptive_sampling.eig import EIGResult, expected_information_gain
from evoprobe.core.provenance import Provenance, RunMetadata
from evoprobe.core.seeding import make_rng
from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.inference.hmm import (
    CANDIDATE_MODELS,
    DEFAULT_MIGRATION_GRID,
    DEFAULT_MUTATION_GRID,
    DEFAULT_SELECTION_GRID,
    Hypothesis,
    ModelComparisonResult,
    Observation,
    ObservationSeries,
    compare_models,
)
from evoprobe.simulation.migration import (
    MigrationConfig,
    simulate_migration_seeded,
)
from evoprobe.simulation.mutation import MutationConfig, simulate_mutation_seeded
from evoprobe.simulation.selection import SelectionConfig, simulate_selection_seeded
from evoprobe.simulation.wright_fisher import WrightFisherConfig, simulate_drift_seeded

MODEL_VERSION = "mvp-synthetic-1"
MAX_POPULATION_SIZE = 100
MAX_GENERATIONS = 120
MAX_OBSERVATIONS = 25
MAX_CANDIDATES = 8
MODEL_FAMILY_PRIOR = 1.0 / len(CANDIDATE_MODELS)

SCIENTIFIC_ASSUMPTIONS: tuple[str, ...] = (
    "This is a synthetic demonstration, not biological validation.",
    "The four candidate hypotheses are standalone statistical models, "
    "not mutually exclusive biological mechanisms.",
    "Posterior probabilities depend on the selected parameter grids, priors and observation model.",
    "Different evolutionary mechanisms can produce similar observations.",
    "The EIG recommendation is conditional on the specified model set and assumptions, "
    "not a clinical or surveillance policy.",
    "The binomial observation model is a simplifying sampling approximation.",
    "Observed sample counts are not treated as true population allele counts.",
    "The initial population allele-copy count is assumed known.",
    "The population is haploid with M = N.",
)


@dataclass(frozen=True, slots=True)
class DemoConfig:
    """Validated configuration for the interactive synthetic demonstration."""

    generating_hypothesis: Hypothesis = Hypothesis.selection
    population_size: int = 50
    initial_copies: int = 10
    generations: int = 60
    seed: int = 0
    selection_coefficient: float = 0.02
    mutation_forward_rate: float = 0.01
    mutation_backward_rate: float = 0.01
    migration_rate: float = 0.1
    source_frequency: float = 0.5
    observation_generations: tuple[int, ...] = (5, 10, 15, 20, 25, 30, 35, 40)
    sample_size: int = 25
    candidate_generations: tuple[int, ...] = (45, 50, 55, 60)
    future_sample_size: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.generating_hypothesis, Hypothesis):
            if isinstance(self.generating_hypothesis, str):
                try:
                    object.__setattr__(
                        self,
                        "generating_hypothesis",
                        Hypothesis(self.generating_hypothesis),
                    )
                except ValueError as exc:
                    raise ValueError(
                        "generating_hypothesis must be drift, selection, mutation, or migration"
                    ) from exc
            else:
                raise TypeError("generating_hypothesis must be a Hypothesis value")
        population_size = require_integer(self.population_size, "population_size")
        if population_size < 1 or population_size > MAX_POPULATION_SIZE:
            raise ValueError(
                f"population_size must be between 1 and {MAX_POPULATION_SIZE}"
            )
        generations = require_integer(self.generations, "generations")
        if generations < 1 or generations > MAX_GENERATIONS:
            raise ValueError(f"generations must be between 1 and {MAX_GENERATIONS}")
        initial_copies = require_integer(self.initial_copies, "initial_copies")
        if initial_copies < 0 or initial_copies > population_size:
            raise ValueError("initial_copies must be between 0 and population_size")
        seed = require_integer(self.seed, "seed")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        sample_size = require_integer(self.sample_size, "sample_size")
        if sample_size < 1 or sample_size > population_size:
            raise ValueError("sample_size must be between 1 and population_size")
        future_sample_size_value = (
            sample_size
            if self.future_sample_size is None
            else require_integer(self.future_sample_size, "future_sample_size")
        )
        if future_sample_size_value < 1 or future_sample_size_value > population_size:
            raise ValueError("future_sample_size must be between 1 and population_size")
        observation_generations = _validated_schedule(
            self.observation_generations,
            "observation_generations",
            limit=MAX_OBSERVATIONS,
            maximum_generation=generations,
        )
        if not observation_generations:
            raise ValueError("at least one observation generation is required")
        candidate_generations = _validated_schedule(
            self.candidate_generations,
            "candidate_generations",
            limit=MAX_CANDIDATES,
            maximum_generation=generations,
        )
        if not candidate_generations:
            raise ValueError("at least one candidate generation is required")
        if candidate_generations[0] <= observation_generations[-1]:
            raise ValueError(
                "candidate generations must be strictly after the final observation"
            )
        selection_coefficient = require_finite_real(
            self.selection_coefficient, "selection_coefficient"
        )
        if selection_coefficient <= -1.0:
            raise ValueError("selection_coefficient must be greater than -1")
        for name, value in (
            ("mutation_forward_rate", self.mutation_forward_rate),
            ("mutation_backward_rate", self.mutation_backward_rate),
            ("migration_rate", self.migration_rate),
            ("source_frequency", self.source_frequency),
        ):
            unit_value = require_finite_real(value, name)
            if unit_value < 0.0 or unit_value > 1.0:
                raise ValueError(f"{name} must be between 0 and 1 inclusive")
        object.__setattr__(self, "population_size", population_size)
        object.__setattr__(self, "generations", generations)
        object.__setattr__(self, "initial_copies", initial_copies)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "sample_size", sample_size)
        object.__setattr__(self, "future_sample_size", future_sample_size_value)
        object.__setattr__(self, "observation_generations", observation_generations)
        object.__setattr__(self, "candidate_generations", candidate_generations)
        object.__setattr__(self, "selection_coefficient", selection_coefficient)
        object.__setattr__(
            self, "mutation_forward_rate", float(self.mutation_forward_rate)
        )
        object.__setattr__(
            self, "mutation_backward_rate", float(self.mutation_backward_rate)
        )
        object.__setattr__(self, "migration_rate", float(self.migration_rate))
        object.__setattr__(self, "source_frequency", float(self.source_frequency))

    @property
    def allele_copy_count(self) -> int:
        return self.population_size

    @property
    def generating_parameters(self) -> dict[str, float]:
        if self.generating_hypothesis is Hypothesis.drift:
            return {}
        if self.generating_hypothesis is Hypothesis.selection:
            return {"selection_coefficient": self.selection_coefficient}
        if self.generating_hypothesis is Hypothesis.mutation:
            return {
                "forward_mutation_rate": self.mutation_forward_rate,
                "backward_mutation_rate": self.mutation_backward_rate,
            }
        return {
            "migration_rate": self.migration_rate,
            "source_frequency": self.source_frequency,
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "generating_hypothesis": self.generating_hypothesis.value,
            "population_size": self.population_size,
            "initial_copies": self.initial_copies,
            "generations": self.generations,
            "seed": self.seed,
            "selection_coefficient": self.selection_coefficient,
            "mutation_forward_rate": self.mutation_forward_rate,
            "mutation_backward_rate": self.mutation_backward_rate,
            "migration_rate": self.migration_rate,
            "source_frequency": self.source_frequency,
            "observation_generations": list(self.observation_generations),
            "sample_size": self.sample_size,
            "candidate_generations": list(self.candidate_generations),
            "future_sample_size": self.future_sample_size,
        }


def _validated_schedule(
    values: Sequence[int],
    name: str,
    *,
    limit: int,
    maximum_generation: int,
) -> tuple[int, ...]:
    if len(values) > limit:
        raise ValueError(f"{name} may contain at most {limit} values")
    converted = tuple(require_integer(value, name) for value in values)
    if any(value < 0 or value > maximum_generation for value in converted):
        raise ValueError(f"{name} values must be between 0 and generations")
    if len(set(converted)) != len(converted):
        raise ValueError(f"{name} values must be unique")
    if list(converted) != sorted(converted):
        raise ValueError(f"{name} values must be strictly increasing")
    return converted


@dataclass(frozen=True, slots=True)
class SyntheticDemoData:
    """Seeded latent trajectory and binomial observations drawn from it."""

    latent_trajectory: tuple[int, ...]
    observations: tuple[Observation, ...]


@dataclass(frozen=True, slots=True)
class DemoAnalysis:
    """Complete deterministic scientific result for one demo configuration."""

    config: DemoConfig
    latent_trajectory: tuple[int, ...]
    observations: tuple[Observation, ...]
    comparison: ModelComparisonResult
    eig: EIGResult
    warnings: tuple[str, ...]
    assumptions: tuple[str, ...] = field(default=SCIENTIFIC_ASSUMPTIONS)
    run_metadata: RunMetadata = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "run_metadata",
            RunMetadata(
                provenance=Provenance.synthetic,
                seed=self.config.seed,
                model_version=MODEL_VERSION,
                code_version=__version__,
                config=self.config.as_dict(),
            ),
        )


def generate_synthetic_data(config: DemoConfig) -> SyntheticDemoData:
    """Generate a latent trajectory and observations from independent named RNG streams."""
    if not isinstance(config, DemoConfig):
        raise TypeError("config must be a DemoConfig")
    m = config.allele_copy_count
    baseline = WrightFisherConfig.haploid(config.population_size)
    hypothesis = config.generating_hypothesis
    latent_stream = ("demo", "latent", hypothesis.value)
    if hypothesis is Hypothesis.drift:
        trajectory = simulate_drift_seeded(
            baseline,
            config.initial_copies,
            config.generations,
            seed=config.seed,
            stream=latent_stream,
        )
    elif hypothesis is Hypothesis.selection:
        selection_config = SelectionConfig(baseline, config.selection_coefficient)
        trajectory = simulate_selection_seeded(
            selection_config,
            config.initial_copies,
            config.generations,
            seed=config.seed,
            stream=latent_stream,
        )
    elif hypothesis is Hypothesis.mutation:
        mutation_config = MutationConfig(
            baseline,
            config.mutation_forward_rate,
            config.mutation_backward_rate,
        )
        trajectory = simulate_mutation_seeded(
            mutation_config,
            config.initial_copies,
            config.generations,
            seed=config.seed,
            stream=latent_stream,
        )
    else:
        migration_config = MigrationConfig(
            baseline,
            config.migration_rate,
            config.source_frequency,
        )
        trajectory = simulate_migration_seeded(
            migration_config,
            config.initial_copies,
            config.generations,
            seed=config.seed,
            stream=latent_stream,
        )
    observation_rng = make_rng(
        config.seed,
        "demo",
        "observations",
        hypothesis.value,
    )
    observations = tuple(
        Observation(
            generation=generation,
            focal_count=int(
                observation_rng.binomial(
                    config.sample_size,
                    int(trajectory[generation]) / m,
                )
            ),
            sample_size=config.sample_size,
        )
        for generation in config.observation_generations
    )
    return SyntheticDemoData(
        latent_trajectory=tuple(int(value) for value in trajectory),
        observations=observations,
    )


def run_demo_analysis(config: DemoConfig) -> DemoAnalysis:
    """Run the full synthetic generate -> infer -> EIG workflow."""
    if not isinstance(config, DemoConfig):
        raise TypeError("config must be a DemoConfig")
    data = generate_synthetic_data(config)
    baseline = WrightFisherConfig.haploid(config.population_size)
    series = ObservationSeries(
        initial_copies=config.initial_copies,
        observations=data.observations,
    )
    comparison = compare_models(baseline, series)
    eig_result = expected_information_gain(
        baseline,
        series,
        comparison.posterior,
        config.candidate_generations,
        config.future_sample_size or config.sample_size,
    )
    warnings = _analysis_warnings(config, comparison, eig_result)
    return DemoAnalysis(
        config=config,
        latent_trajectory=data.latent_trajectory,
        observations=data.observations,
        comparison=comparison,
        eig=eig_result,
        warnings=warnings,
    )


def _analysis_warnings(
    config: DemoConfig,
    comparison: ModelComparisonResult,
    eig_result: EIGResult,
) -> tuple[str, ...]:
    warnings: list[str] = []
    maximum_posterior = max(comparison.posterior.values())
    if maximum_posterior < 0.6:
        warnings.append(
            "Posterior support is spread across multiple model families; "
            "the mechanisms may be confounded."
        )
    if config.initial_copies == 0 or config.initial_copies == config.allele_copy_count:
        warnings.append(
            "The population starts at an absorbing boundary, so mechanisms may be unidentifiable."
        )
    tied = [
        candidate.generation
        for candidate in eig_result.candidates
        if candidate.tied_for_maximum
    ]
    if len(tied) > 1:
        warnings.append(
            "Multiple candidate times are tied within the documented EIG tolerance; "
            "the first is recommended deterministically."
        )
    near_tied = [
        candidate.generation
        for candidate in eig_result.candidates
        if candidate.near_tied_for_maximum
    ]
    if near_tied:
        warnings.append(
            "One or more candidate times are near-tied with the maximum EIG; "
            "the recommendation is not decisive."
        )
    if any(candidate.eig < 0.0 for candidate in eig_result.candidates):
        warnings.append(
            "One or more EIG values are negative by floating-point roundoff; "
            "values are reported unclamped."
        )
    if not math.isfinite(maximum_posterior):
        warnings.append("Posterior probabilities are not finite.")
    return tuple(warnings)


def fixed_grids() -> dict[str, object]:
    """Return the fixed inference grids and prior assumptions for API display."""
    return {
        "selection": list(DEFAULT_SELECTION_GRID),
        "mutation": [list(pair) for pair in DEFAULT_MUTATION_GRID],
        "migration": [list(pair) for pair in DEFAULT_MIGRATION_GRID],
        "drift": [],
        "model_family_prior": {
            hypothesis.value: MODEL_FAMILY_PRIOR for hypothesis in CANDIDATE_MODELS
        },
        "within_family_prior": "equal normalized weight over each fixed grid",
    }


__all__ = [
    "DemoAnalysis",
    "DemoConfig",
    "MAX_CANDIDATES",
    "MAX_GENERATIONS",
    "MAX_OBSERVATIONS",
    "MAX_POPULATION_SIZE",
    "MODEL_FAMILY_PRIOR",
    "MODEL_VERSION",
    "SCIENTIFIC_ASSUMPTIONS",
    "SyntheticDemoData",
    "fixed_grids",
    "generate_synthetic_data",
    "run_demo_analysis",
]
