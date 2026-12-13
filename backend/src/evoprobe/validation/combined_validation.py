"""Pre-registered synthetic validation for the combined-mechanism foundation.

All results are synthetic method-validation results. They are not empirical biological
findings. The scenario manifest is in ``research/validation/phase1_combined_manifest.md``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.seeding import make_rng
from evoprobe.inference.combined import (
    CombinedInferenceResult,
    CombinedParameterization,
    combined_mechanism_prior,
    combined_model_evidence,
    combined_parameter_grid,
)
from evoprobe.inference.hmm import Observation, ObservationSeries
from evoprobe.simulation.combined import (
    CombinedConfig,
    combined_post_operator_frequency,
    simulate_combined,
)
from evoprobe.simulation.initial_state import (
    InitialStateSummary,
    beta_binomial_initial_state,
    initial_state_from_observation,
    initial_state_summary,
    point_mass_initial_state,
    sample_initial_copies,
)
from evoprobe.simulation.wright_fisher import WrightFisherConfig

VALIDATION_POPULATION_SIZE = 40
VALIDATION_GENERATIONS = 50
VALIDATION_OBSERVATION_GENERATIONS: tuple[int, ...] = (5, 10, 15, 20, 25, 30, 35, 40, 45)
VALIDATION_SAMPLE_SIZE = 25
VALIDATION_BASELINE_SAMPLE_SIZE = 25
VALIDATION_SEEDS: tuple[int, ...] = (11, 12, 13)
VALIDATION_GRID: tuple[CombinedParameterization, ...] = combined_parameter_grid()
VALIDATION_HIERARCHICAL_ACTIVATION_PROBABILITY = 0.5
PROCESS_NAMES: tuple[str, ...] = ("mutation", "migration", "selection")
PARAMETER_NAMES: tuple[str, ...] = (
    "selection_coefficient",
    "forward_mutation_rate",
    "backward_mutation_rate",
    "migration_rate",
    "source_frequency",
)


@dataclass(frozen=True, slots=True)
class InitialStateSpec:
    """How a scenario constructs its true initial state."""

    kind: Literal["fixed", "beta_binomial"]
    fixed_fraction: float = 0.2
    beta_alpha: float = 1.0
    beta_beta: float = 1.0


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """One pre-registered synthetic validation scenario."""

    name: str
    description: str
    parameters: CombinedParameterization
    initial_state: InitialStateSpec
    expected_active: tuple[str, ...]
    confounding_parameters: CombinedParameterization | None = None
    seeds: tuple[int, ...] = VALIDATION_SEEDS


@dataclass(frozen=True, slots=True)
class ScenarioDataset:
    """Synthetic data and the initial-state prior supplied to inference."""

    true_parameters: CombinedParameterization
    initial_distribution: NDArray[np.float64]
    initial_copies: int
    baseline_focal_count: int
    baseline_sample_size: int
    inference_initial_distribution: NDArray[np.float64]
    observations: tuple[Observation, ...]
    series: ObservationSeries


@dataclass(frozen=True, slots=True)
class ReplicateResult:
    """Evaluation of one scenario/seed replicate."""

    scenario_name: str
    seed: int
    true_parameters: CombinedParameterization
    projected_parameters: CombinedParameterization
    joint_recovery_posterior: float
    nearest_marginal_mass: dict[str, float]
    credible_intervals: dict[str, tuple[float, float]]
    coverage: dict[str, bool]
    mechanism_probabilities: dict[str, float]
    false_positives: tuple[str, ...]
    false_negatives: tuple[str, ...]
    all_off_posterior: float
    max_posterior: float
    posterior_entropy: float
    effective_parameterizations: float
    initial_state: InitialStateSummary
    true_signature_posterior: float
    confounder_signature_posterior: float | None
    confounder_trajectory_max_abs_difference: float | None


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    """Aggregate metrics for one scenario over its pre-registered seeds."""

    name: str
    description: str
    expected_active: tuple[str, ...]
    seeds: tuple[int, ...]
    true_parameters: CombinedParameterization
    replicates: tuple[ReplicateResult, ...]
    mean_joint_recovery_posterior: float
    mean_nearest_marginal_mass: dict[str, float]
    coverage_counts: dict[str, int]
    coverage_trials: dict[str, int]
    false_positive_counts: dict[str, int]
    false_positive_trials: dict[str, int]
    false_negative_counts: dict[str, int]
    false_negative_trials: dict[str, int]
    mean_max_posterior: float
    mean_effective_parameterizations: float
    mean_all_off_posterior: float
    mean_true_signature_posterior: float
    mean_confounder_signature_posterior: float | None
    confounder_trajectory_max_abs_difference: float | None


def _scenario(
    name: str,
    description: str,
    parameters: CombinedParameterization,
    initial_state: InitialStateSpec,
    expected_active: tuple[str, ...],
    confounding_parameters: CombinedParameterization | None = None,
) -> ScenarioSpec:
    return ScenarioSpec(
        name=name,
        description=description,
        parameters=parameters,
        initial_state=initial_state,
        expected_active=expected_active,
        confounding_parameters=confounding_parameters,
    )


VALIDATION_SCENARIOS: tuple[ScenarioSpec, ...] = (
    _scenario(
        "mutation_drift",
        "Mutation plus drift, with selection and migration disabled.",
        CombinedParameterization(forward_mutation_rate=0.02, backward_mutation_rate=0.02),
        InitialStateSpec(kind="fixed", fixed_fraction=0.2),
        ("mutation",),
    ),
    _scenario(
        "standing_selection",
        "Selection acting on standing variation represented by the initial state.",
        CombinedParameterization(selection_coefficient=0.03),
        InitialStateSpec(kind="beta_binomial", beta_alpha=6.0, beta_beta=14.0),
        ("selection",),
    ),
    _scenario(
        "mutation_migration_drift",
        "Mutation and migration acting together with drift.",
        CombinedParameterization(
            forward_mutation_rate=0.01,
            backward_mutation_rate=0.01,
            migration_rate=0.1,
            source_frequency=0.8,
        ),
        InitialStateSpec(kind="fixed", fixed_fraction=0.2),
        ("mutation", "migration"),
    ),
    _scenario(
        "all_components",
        "Standing variation plus mutation, migration, selection and drift.",
        CombinedParameterization(
            selection_coefficient=0.03,
            forward_mutation_rate=0.01,
            backward_mutation_rate=0.01,
            migration_rate=0.1,
            source_frequency=0.8,
        ),
        InitialStateSpec(kind="beta_binomial", beta_alpha=6.0, beta_beta=14.0),
        ("mutation", "migration", "selection"),
    ),
    _scenario(
        "drift_only",
        "All process mechanisms disabled; drift only.",
        CombinedParameterization(),
        InitialStateSpec(kind="fixed", fixed_fraction=0.2),
        (),
    ),
    _scenario(
        "mutation_only",
        "Mutation plus drift, with selection and migration disabled.",
        CombinedParameterization(forward_mutation_rate=0.02, backward_mutation_rate=0.02),
        InitialStateSpec(kind="fixed", fixed_fraction=0.2),
        ("mutation",),
    ),
    _scenario(
        "migration_only",
        "Migration plus drift, with mutation and selection disabled.",
        CombinedParameterization(migration_rate=0.1, source_frequency=0.8),
        InitialStateSpec(kind="fixed", fixed_fraction=0.2),
        ("migration",),
    ),
    _scenario(
        "selection_only",
        "Selection plus drift, with mutation and migration disabled.",
        CombinedParameterization(selection_coefficient=0.03),
        InitialStateSpec(kind="fixed", fixed_fraction=0.2),
        ("selection",),
    ),
    _scenario(
        "confounded_selection_mutation",
        "Selection-only data with a pre-registered mutation-only confounder.",
        CombinedParameterization(selection_coefficient=0.03),
        InitialStateSpec(kind="fixed", fixed_fraction=0.2),
        ("selection",),
        confounding_parameters=CombinedParameterization(forward_mutation_rate=0.01),
    ),
)


def _true_initial_distribution(
    initial: InitialStateSpec,
    m: int,
) -> NDArray[np.float64]:
    if initial.kind == "fixed":
        copies = int(round(initial.fixed_fraction * m))
        return point_mass_initial_state(m, copies)
    return beta_binomial_initial_state(m, initial.beta_alpha, initial.beta_beta)


def simulate_scenario(
    scenario: ScenarioSpec,
    seed: int,
    *,
    population_size: int = VALIDATION_POPULATION_SIZE,
    generations: int = VALIDATION_GENERATIONS,
    observation_generations: tuple[int, ...] = VALIDATION_OBSERVATION_GENERATIONS,
    sample_size: int = VALIDATION_SAMPLE_SIZE,
    baseline_sample_size: int = VALIDATION_BASELINE_SAMPLE_SIZE,
) -> ScenarioDataset:
    """Generate one reproducible synthetic dataset from known ground truth."""
    baseline = WrightFisherConfig.haploid(population_size)
    m = baseline.allele_copy_count
    initial_distribution = _true_initial_distribution(scenario.initial_state, m)
    initial_rng = make_rng(seed, "validation", scenario.name, "initial")
    initial_copies = sample_initial_copies(initial_distribution, m, initial_rng)
    baseline_rng = make_rng(seed, "validation", scenario.name, "baseline")
    baseline_focal_count = int(
        baseline_rng.binomial(baseline_sample_size, initial_copies / m)
    )
    inference_initial = initial_state_from_observation(
        baseline_focal_count,
        baseline_sample_size,
        m,
    )

    config = CombinedConfig(
        baseline=baseline,
        selection_coefficient=scenario.parameters.selection_coefficient,
        forward_mutation_rate=scenario.parameters.forward_mutation_rate,
        backward_mutation_rate=scenario.parameters.backward_mutation_rate,
        migration_rate=scenario.parameters.migration_rate,
        source_frequency=scenario.parameters.source_frequency,
    )
    trajectory = simulate_combined(
        config,
        initial_copies,
        generations,
        make_rng(seed, "validation", scenario.name, "trajectory"),
    )
    observation_rng = make_rng(seed, "validation", scenario.name, "observations")
    observations = tuple(
        Observation(
            generation=generation,
            focal_count=int(
                observation_rng.binomial(sample_size, int(trajectory[generation]) / m)
            ),
            sample_size=sample_size,
        )
        for generation in observation_generations
    )
    return ScenarioDataset(
        true_parameters=scenario.parameters,
        initial_distribution=initial_distribution,
        initial_copies=initial_copies,
        baseline_focal_count=baseline_focal_count,
        baseline_sample_size=baseline_sample_size,
        inference_initial_distribution=inference_initial,
        observations=observations,
        series=ObservationSeries(initial_copies=initial_copies, observations=observations),
    )


def _nearest(value: float, values: tuple[float, ...]) -> float:
    return min(values, key=lambda candidate: abs(candidate - value))


def _project_parameterization(
    parameterization: CombinedParameterization,
    grid: tuple[CombinedParameterization, ...],
) -> CombinedParameterization:
    selection_values = tuple(sorted({item.selection_coefficient for item in grid}))
    forward_values = tuple(sorted({item.forward_mutation_rate for item in grid}))
    backward_values = tuple(sorted({item.backward_mutation_rate for item in grid}))
    migration_values = tuple(sorted({item.migration_rate for item in grid}))
    source_values = tuple(sorted({item.source_frequency for item in grid}))
    projected = CombinedParameterization(
        selection_coefficient=_nearest(
            parameterization.selection_coefficient, selection_values
        ),
        forward_mutation_rate=_nearest(
            parameterization.forward_mutation_rate, forward_values
        ),
        backward_mutation_rate=_nearest(
            parameterization.backward_mutation_rate, backward_values
        ),
        migration_rate=_nearest(parameterization.migration_rate, migration_values),
        source_frequency=(
            0.0
            if parameterization.migration_rate == 0.0
            else _nearest(parameterization.source_frequency, source_values)
        ),
    )
    if projected not in grid:
        raise ValueError("projected parameterization is not in the combined grid")
    return projected


def _credible_interval(
    marginal: dict[float, float],
    level: float = 0.9,
) -> tuple[float, float]:
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    ordered = sorted(marginal.items())
    tail = (1.0 - level) / 2.0
    lower_target = tail
    upper_target = 1.0 - tail
    cumulative = 0.0
    lower = ordered[0][0]
    upper = ordered[-1][0]
    lower_found = False
    for value, weight in ordered:
        cumulative += weight
        if not lower_found and cumulative >= lower_target:
            lower = value
            lower_found = True
        if cumulative >= upper_target:
            upper = value
            break
    return lower, upper


def _signature(parameterization: CombinedParameterization) -> tuple[bool, bool, bool]:
    return (
        parameterization.mutation_active,
        parameterization.migration_active,
        parameterization.selection_active,
    )


def _signature_posterior(
    inference: CombinedInferenceResult,
    parameterization: CombinedParameterization,
) -> float:
    target = _signature(parameterization)
    return sum(
        weight
        for item, weight in inference.posterior.items()
        if _signature(item) == target
    )


def _active_parameter_names(
    parameterization: CombinedParameterization,
) -> tuple[str, ...]:
    names: list[str] = []
    if parameterization.mutation_active:
        names.extend(("forward_mutation_rate", "backward_mutation_rate"))
    if parameterization.migration_active:
        names.extend(("migration_rate", "source_frequency"))
    if parameterization.selection_active:
        names.append("selection_coefficient")
    return tuple(names)


def _deterministic_trajectory(
    parameterization: CombinedParameterization,
    initial_frequency: float,
    generations: int,
) -> NDArray[np.float64]:
    trajectory = np.empty(generations + 1, dtype=np.float64)
    trajectory[0] = initial_frequency
    for generation in range(1, generations + 1):
        trajectory[generation] = combined_post_operator_frequency(
            float(trajectory[generation - 1]),
            selection_coefficient=parameterization.selection_coefficient,
            forward_mutation_rate=parameterization.forward_mutation_rate,
            backward_mutation_rate=parameterization.backward_mutation_rate,
            migration_rate=parameterization.migration_rate,
            source_frequency=parameterization.source_frequency,
        )
    return trajectory


def evaluate_replicate(
    scenario: ScenarioSpec,
    seed: int,
    *,
    grid: tuple[CombinedParameterization, ...] = VALIDATION_GRID,
    prior: dict[CombinedParameterization, float] | None = None,
) -> ReplicateResult:
    """Run one scenario/seed and compute pre-registered metrics."""
    dataset = simulate_scenario(scenario, seed)
    baseline = WrightFisherConfig.haploid(VALIDATION_POPULATION_SIZE)
    inference = combined_model_evidence(
        baseline,
        dataset.series,
        dataset.inference_initial_distribution,
        grid=grid,
        prior=prior,
    )
    projected = _project_parameterization(scenario.parameters, grid)
    nearest_marginal_mass: dict[str, float] = {}
    credible_intervals: dict[str, tuple[float, float]] = {}
    coverage: dict[str, bool] = {}
    for parameter in _active_parameter_names(scenario.parameters):
        marginal = inference.marginal(parameter)
        true_value = getattr(scenario.parameters, parameter)
        nearest = min(marginal, key=lambda candidate: abs(candidate - true_value))
        nearest_marginal_mass[parameter] = marginal[nearest]
        interval = _credible_interval(marginal)
        credible_intervals[parameter] = interval
        coverage[parameter] = interval[0] <= true_value <= interval[1]

    false_positives = tuple(
        process
        for process in PROCESS_NAMES
        if process not in scenario.expected_active
        and inference.mechanism_probabilities[process] >= 0.5
    )
    false_negatives = tuple(
        process
        for process in PROCESS_NAMES
        if process in scenario.expected_active
        and inference.mechanism_probabilities[process] < 0.5
    )
    true_signature_posterior = _signature_posterior(inference, scenario.parameters)
    confounder_signature_posterior = None
    trajectory_difference = None
    if scenario.confounding_parameters is not None:
        confounder_signature_posterior = _signature_posterior(
            inference, scenario.confounding_parameters
        )
        initial_mean = initial_state_summary(
            dataset.initial_distribution,
            VALIDATION_POPULATION_SIZE,
        ).mean_frequency
        true_trajectory = _deterministic_trajectory(
            scenario.parameters,
            initial_mean,
            VALIDATION_GENERATIONS,
        )
        confounder_trajectory = _deterministic_trajectory(
            scenario.confounding_parameters,
            initial_mean,
            VALIDATION_GENERATIONS,
        )
        trajectory_difference = float(
            np.max(np.abs(true_trajectory - confounder_trajectory))
        )
    return ReplicateResult(
        scenario_name=scenario.name,
        seed=seed,
        true_parameters=scenario.parameters,
        projected_parameters=projected,
        joint_recovery_posterior=inference.posterior.get(projected, 0.0),
        nearest_marginal_mass=nearest_marginal_mass,
        credible_intervals=credible_intervals,
        coverage=coverage,
        mechanism_probabilities=dict(inference.mechanism_probabilities),
        false_positives=false_positives,
        false_negatives=false_negatives,
        all_off_posterior=inference.all_off_posterior,
        max_posterior=inference.max_posterior,
        posterior_entropy=inference.posterior_entropy,
        effective_parameterizations=inference.effective_parameterizations,
        initial_state=inference.initial_state,
        true_signature_posterior=true_signature_posterior,
        confounder_signature_posterior=confounder_signature_posterior,
        confounder_trajectory_max_abs_difference=trajectory_difference,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize_scenario(
    scenario: ScenarioSpec,
    replicates: tuple[ReplicateResult, ...],
) -> ScenarioSummary:
    parameter_names = _active_parameter_names(scenario.parameters)
    coverage_counts = {
        parameter: sum(result.coverage[parameter] for result in replicates)
        for parameter in parameter_names
    }
    coverage_trials = {parameter: len(replicates) for parameter in parameter_names}
    nearest_means = {
        parameter: _mean(
            [result.nearest_marginal_mass[parameter] for result in replicates]
        )
        for parameter in parameter_names
    }
    false_positive_counts = {
        process: sum(process in result.false_positives for result in replicates)
        for process in PROCESS_NAMES
    }
    false_positive_trials = {
        process: len(replicates)
        if process not in scenario.expected_active
        else 0
        for process in PROCESS_NAMES
    }
    false_negative_counts = {
        process: sum(process in result.false_negatives for result in replicates)
        for process in PROCESS_NAMES
    }
    false_negative_trials = {
        process: len(replicates) if process in scenario.expected_active else 0
        for process in PROCESS_NAMES
    }
    confounder_values = [
        result.confounder_signature_posterior
        for result in replicates
        if result.confounder_signature_posterior is not None
    ]
    confounder_differences = [
        result.confounder_trajectory_max_abs_difference
        for result in replicates
        if result.confounder_trajectory_max_abs_difference is not None
    ]
    return ScenarioSummary(
        name=scenario.name,
        description=scenario.description,
        expected_active=scenario.expected_active,
        seeds=scenario.seeds,
        true_parameters=scenario.parameters,
        replicates=replicates,
        mean_joint_recovery_posterior=_mean(
            [result.joint_recovery_posterior for result in replicates]
        ),
        mean_nearest_marginal_mass=nearest_means,
        coverage_counts=coverage_counts,
        coverage_trials=coverage_trials,
        false_positive_counts=false_positive_counts,
        false_positive_trials=false_positive_trials,
        false_negative_counts=false_negative_counts,
        false_negative_trials=false_negative_trials,
        mean_max_posterior=_mean([result.max_posterior for result in replicates]),
        mean_effective_parameterizations=_mean(
            [result.effective_parameterizations for result in replicates]
        ),
        mean_all_off_posterior=_mean(
            [result.all_off_posterior for result in replicates]
        ),
        mean_true_signature_posterior=_mean(
            [result.true_signature_posterior for result in replicates]
        ),
        mean_confounder_signature_posterior=(
            _mean(confounder_values) if confounder_values else None
        ),
        confounder_trajectory_max_abs_difference=(
            _mean(confounder_differences) if confounder_differences else None
        ),
    )


def run_validation(
    scenarios: tuple[ScenarioSpec, ...] = VALIDATION_SCENARIOS,
    *,
    grid: tuple[CombinedParameterization, ...] = VALIDATION_GRID,
    prior: dict[CombinedParameterization, float] | None = None,
) -> tuple[ScenarioSummary, ...]:
    """Run all pre-registered scenarios and return exact aggregates."""
    summaries = []
    for scenario in scenarios:
        replicates = tuple(
            evaluate_replicate(scenario, seed, grid=grid, prior=prior)
            for seed in scenario.seeds
        )
        summaries.append(summarize_scenario(scenario, replicates))
    return tuple(summaries)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prior",
        choices=("equal", "hierarchical"),
        default="equal",
        help="equal-parameterization prior (primary) or mechanism-activation sensitivity prior",
    )
    args = parser.parse_args(argv)
    prior = (
        None
        if args.prior == "equal"
        else combined_mechanism_prior(
            grid=VALIDATION_GRID,
            activation_probability=VALIDATION_HIERARCHICAL_ACTIVATION_PROBABILITY,
        )
    )
    summaries = run_validation(prior=prior)
    print(json.dumps([asdict(summary) for summary in summaries], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
