from __future__ import annotations

import numpy as np
import pytest

from evoprobe.inference.combined import (
    combined_candidate_prior,
    combined_log_likelihood,
    combined_parameter_grid,
)
from evoprobe.validation.combined_validation import simulate_scenario
from evoprobe.validation.phase1b_validation import (
    CALIBRATION_CONFIG,
    HELDOUT_CONFIG,
    SplitCache,
    _auroc_rows,
    _binary_metrics,
    _manifest_payload,
    build_scenarios,
    clopper_pearson,
)


def test_phase1b_scenario_counts_match_preregistration() -> None:
    calibration = build_scenarios(CALIBRATION_CONFIG)
    heldout = build_scenarios(HELDOUT_CONFIG)
    assert len(calibration) == 74
    assert len(heldout) == 74
    assert sum(len(item.seeds) for item in calibration) == 1850
    assert sum(len(item.seeds) for item in heldout) == 2220
    assert sum(item.family == "factorial" for item in calibration) == 60
    assert sum(item.family == "confounded" for item in calibration) == 14
    assert len({item.scenario_id for item in calibration}) == len(calibration)
    assert len({item.scenario_id for item in heldout}) == len(heldout)
    assert "cal-f-101-strong-beta30c20-n30" in {
        item.scenario_id for item in calibration
    }
    assert "held-f-000-none-fixed35-n15" in {
        item.scenario_id for item in heldout
    }


def test_phase1b_manifest_hashes_are_deterministic() -> None:
    first = _manifest_payload()
    second = _manifest_payload()
    assert first == second
    assert first["splits"]["calibration"]["scenario_count"] == 74  # type: ignore[index]
    assert first["splits"]["heldout"]["replicate_count"] == 2220  # type: ignore[index]


def test_phase1b_signature_masks_are_a_partition() -> None:
    cache = SplitCache.build(CALIBRATION_CONFIG)
    counts = np.zeros(len(cache.grid), dtype=np.int64)
    for mask in cache.signature_masks.values():
        counts += mask.astype(np.int64)
    assert np.all(counts == 1)
    assert float(cache.prior_vectors["C3"].sum()) == pytest.approx(1.0)


def test_batched_log_evidence_matches_reference_filter() -> None:
    scenario = next(
        item
        for item in build_scenarios(CALIBRATION_CONFIG)
        if item.scenario_id == "cal-f-100-weak-fixed20-n10"
    )
    cache = SplitCache.build(CALIBRATION_CONFIG)
    dataset = simulate_scenario(
        scenario.spec,
        scenario.seeds[0],
        population_size=scenario.config.population_size,
        generations=scenario.config.generations,
        observation_generations=scenario.config.observation_generations,
        sample_size=scenario.sample_size,
        baseline_sample_size=scenario.config.baseline_sample_size,
    )
    batch = cache.log_evidence(dataset.series, dataset.inference_initial_distribution)
    reference = np.asarray(
        [
            combined_log_likelihood(
                cache.baseline,
                dataset.series,
                dataset.inference_initial_distribution,
                parameterization,
            )
            for parameterization in combined_parameter_grid()
        ]
    )
    assert batch == pytest.approx(reference, rel=1e-12, abs=1e-12)


def test_batched_posterior_matches_log_evidence_normalization() -> None:
    scenario = next(
        item
        for item in build_scenarios(CALIBRATION_CONFIG)
        if item.scenario_id == "cal-f-101-strong-beta30c20-n30"
    )
    cache = SplitCache.build(CALIBRATION_CONFIG)
    dataset = simulate_scenario(
        scenario.spec,
        scenario.seeds[0],
        population_size=scenario.config.population_size,
        generations=scenario.config.generations,
        observation_generations=scenario.config.observation_generations,
        sample_size=scenario.sample_size,
        baseline_sample_size=scenario.config.baseline_sample_size,
    )
    log_evidence = cache.log_evidence(
        dataset.series, dataset.inference_initial_distribution
    )
    posterior = cache.posterior(log_evidence, "C3")
    prior = cache.prior_vectors["C3"]
    expected = np.exp(np.log(prior) + log_evidence - np.max(np.log(prior) + log_evidence))
    expected /= expected.sum()
    assert posterior == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert posterior.sum() == pytest.approx(1.0)


def test_clopper_pearson_known_values() -> None:
    lower, upper = clopper_pearson(5, 10)
    assert lower == pytest.approx(0.187086, abs=1e-5)
    assert upper == pytest.approx(0.812914, abs=1e-5)
    lower, upper = clopper_pearson(0, 10)
    assert lower == 0.0
    assert upper == pytest.approx(0.308497, abs=1e-5)
    lower, upper = clopper_pearson(10, 10)
    assert lower == pytest.approx(0.691503, abs=1e-5)
    assert upper == 1.0
    assert clopper_pearson(0, 0) == (0.0, 1.0)


def test_auroc_rows_handles_ties_and_classes() -> None:
    probabilities = np.asarray(
        [[0.1, 0.4, 0.35, 0.8], [0.2, 0.2, 0.8, 0.8]], dtype=np.float64
    )
    labels = np.asarray([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=np.int_)
    auroc = _auroc_rows(probabilities, labels)
    assert auroc[0] == pytest.approx(0.75)
    assert auroc[1] == pytest.approx(0.5)


def test_binary_metrics_use_activation_threshold() -> None:
    probabilities = np.asarray([0.1, 0.49, 0.5, 0.9], dtype=np.float64)
    labels = np.asarray([0, 1, 0, 1], dtype=np.int_)
    metrics = _binary_metrics(probabilities, labels)
    assert metrics["precision"]["successes"] == 1
    assert metrics["precision"]["trials"] == 2
    assert metrics["recall"]["successes"] == 1
    assert metrics["recall"]["trials"] == 2
    assert metrics["false_positive_rate"]["successes"] == 1
    assert metrics["false_negative_rate"]["successes"] == 1


def test_phase1b_candidate_prior_has_no_zero_weights() -> None:
    grid = combined_parameter_grid()
    for candidate in ("R0", "R1", "C1", "C2", "C3", "C4"):
        prior = combined_candidate_prior(candidate, grid=grid)
        assert min(prior.values()) > 0.0
