from __future__ import annotations

from dataclasses import asdict

import pytest

from evoprobe.inference.combined import combined_mechanism_prior
from evoprobe.validation.combined_validation import (
    VALIDATION_GRID,
    VALIDATION_SCENARIOS,
    ScenarioSummary,
    run_validation,
    simulate_scenario,
)


@pytest.fixture(scope="module")
def summaries() -> tuple[ScenarioSummary, ...]:
    return run_validation()


def test_preregistered_manifest_covers_required_scenarios() -> None:
    names = {scenario.name for scenario in VALIDATION_SCENARIOS}
    assert names == {
        "mutation_drift",
        "standing_selection",
        "mutation_migration_drift",
        "all_components",
        "drift_only",
        "mutation_only",
        "migration_only",
        "selection_only",
        "confounded_selection_mutation",
    }
    all_components = next(
        scenario for scenario in VALIDATION_SCENARIOS if scenario.name == "all_components"
    )
    assert all_components.expected_active == ("mutation", "migration", "selection")
    assert all_components.initial_state.kind == "beta_binomial"


def test_scenario_simulation_is_seeded_and_reproducible() -> None:
    scenario = next(
        scenario for scenario in VALIDATION_SCENARIOS if scenario.name == "all_components"
    )
    first = simulate_scenario(scenario, 11)
    second = simulate_scenario(scenario, 11)
    other = simulate_scenario(scenario, 12)

    assert first.initial_copies == second.initial_copies
    assert first.observations == second.observations
    assert first.inference_initial_distribution.tolist() == (
        second.inference_initial_distribution.tolist()
    )
    assert first.observations != other.observations


def test_validation_runs_all_scenarios_and_reports_normalized_metrics(
    summaries: tuple[ScenarioSummary, ...],
) -> None:
    assert len(summaries) == len(VALIDATION_SCENARIOS)
    for summary in summaries:
        assert len(summary.replicates) == len(summary.seeds)
        assert 0.0 <= summary.mean_joint_recovery_posterior <= 1.0
        assert 0.0 <= summary.mean_max_posterior <= 1.0
        assert 0.0 <= summary.mean_all_off_posterior <= 1.0
        assert 1.0 <= summary.mean_effective_parameterizations <= 125.0
        for parameter, count in summary.coverage_counts.items():
            assert 0 <= count <= summary.coverage_trials[parameter]
        for process, count in summary.false_positive_counts.items():
            assert 0 <= count <= summary.false_positive_trials[process]
        for process, count in summary.false_negative_counts.items():
            assert 0 <= count <= summary.false_negative_trials[process]


def test_validation_accepts_a_mechanism_activation_prior() -> None:
    scenario = next(
        scenario for scenario in VALIDATION_SCENARIOS if scenario.name == "drift_only"
    )
    prior = combined_mechanism_prior(grid=VALIDATION_GRID, activation_probability=0.5)
    summary = run_validation(scenarios=(scenario,), prior=prior)[0]
    assert sum(summary.false_positive_trials.values()) == 9
    assert sum(summary.false_negative_trials.values()) == 0
    assert all(
        0.0 <= value <= 1.0
        for result in summary.replicates
        for value in result.mechanism_probabilities.values()
    )


def test_validation_is_deterministic_for_fixed_scenarios() -> None:
    scenario = next(
        scenario for scenario in VALIDATION_SCENARIOS if scenario.name == "drift_only"
    )
    first = asdict(run_validation(scenarios=(scenario,))[0])
    second = asdict(run_validation(scenarios=(scenario,))[0])
    assert first == second


def test_confounded_scenario_has_a_pre_registered_nearby_explanation(
    summaries: tuple[ScenarioSummary, ...],
) -> None:
    summary = next(
        summary
        for summary in summaries
        if summary.name == "confounded_selection_mutation"
    )
    assert summary.mean_confounder_signature_posterior is not None
    assert summary.confounder_trajectory_max_abs_difference is not None
    assert summary.confounder_trajectory_max_abs_difference < 0.1
    assert 0.0 <= summary.mean_confounder_signature_posterior <= 1.0
