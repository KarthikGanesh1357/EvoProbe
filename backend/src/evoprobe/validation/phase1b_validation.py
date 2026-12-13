"""Pre-registered Phase 1b prior calibration and one-time held-out validation.

This module only runs synthetic method-validation experiments. It never changes the
combined kernel. Calibration may select one of the pre-registered activation priors;
held-out scenarios are locked until that selection is frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.seeding import derive_seed, make_rng
from evoprobe.inference.combined import (
    CombinedParameterization,
    combined_candidate_prior,
    combined_parameter_grid,
)
from evoprobe.inference.hmm import ObservationSeries, binomial_log_pmf
from evoprobe.simulation.combined import (
    CombinedConfig,
    combined_transition_matrix,
    simulate_combined,
)
from evoprobe.simulation.initial_state import (
    beta_binomial_initial_state,
    initial_state_summary,
    point_mass_initial_state,
    sample_initial_copies,
)
from evoprobe.simulation.wright_fisher import WrightFisherConfig
from evoprobe.validation.combined_validation import (
    InitialStateSpec,
    ScenarioDataset,
    ScenarioSpec,
    _active_parameter_names,
    _credible_interval,
    _deterministic_trajectory,
    _project_parameterization,
    _signature,
    simulate_scenario,
)

PROTOCOL_ID = "phase1b"
MODEL_VERSION = "combined_mechanism-0.1"
PROVENANCE = "synthetic"
CALIBRATION_ROOT_SEED = 20261210
HELDOUT_ROOT_SEED = 20261211
BOOTSTRAP_SEED = 20261212
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_CHUNK = 2_000
RATE_LEVEL = 0.95
COVERAGE_LEVEL = 0.90
ACTIVATION_THRESHOLD = 0.5

CANDIDATE_IDS: tuple[str, ...] = ("R0", "R1", "C1", "C2", "C3", "C4")
ELIGIBLE_CANDIDATE_IDS: tuple[str, ...] = ("C1", "C2", "C3", "C4")
COMPLEXITY_ORDER = {"C1": 0, "C2": 1, "C3": 2, "C4": 3}
PROCESS_NAMES: tuple[str, ...] = ("mutation", "migration", "selection")
PARAMETER_NAMES: tuple[str, ...] = (
    "selection_coefficient",
    "forward_mutation_rate",
    "backward_mutation_rate",
    "migration_rate",
    "source_frequency",
)
PATTERN_BITS: tuple[str, ...] = ("000", "100", "010", "001", "110", "101", "011", "111")
PATTERN_ACTIVE: dict[str, tuple[str, ...]] = {
    "000": (),
    "100": ("mutation",),
    "010": ("migration",),
    "001": ("selection",),
    "110": ("mutation", "migration"),
    "101": ("mutation", "selection"),
    "011": ("migration", "selection"),
    "111": ("mutation", "migration", "selection"),
}
CONFOUNDED_CASES: tuple[tuple[str, str, str], ...] = (
    ("cf_sel_mig", "001", "selection_vs_migration"),
    ("cf_sel_mut", "001", "selection_vs_mutation"),
    ("cf_mut_mig", "100", "mutation_vs_migration"),
    ("cf_standing_mut", "000", "standing_variation_vs_mutation"),
    ("cf_weak_sel_drift", "001", "weak_selection_vs_drift"),
    ("cf_weak_mig_drift", "010", "weak_migration_vs_drift"),
    ("cf_neg_sel_drift", "001", "negative_selection_vs_drift"),
)

REPO_ROOT = Path(__file__).resolve().parents[4]
VALIDATION_DIR = REPO_ROOT / "research" / "validation"
MANIFEST_PATH = VALIDATION_DIR / "phase1b_scenario_manifest.json"
SEED_MANIFEST_PATH = VALIDATION_DIR / "phase1b_seed_manifest.json"
LOCK_PATH = VALIDATION_DIR / "phase1b_protocol_lock.json"
CALIBRATION_RESULTS_PATH = VALIDATION_DIR / "phase1b_calibration_results.json"
SELECTION_PATH = VALIDATION_DIR / "phase1b_selection.json"
HELDOUT_RESULTS_PATH = VALIDATION_DIR / "phase1b_heldout_results.json"
PRIOR_PREDICTIVE_PATH = VALIDATION_DIR / "phase1b_prior_predictive_checks.json"

PROTOCOL_DOCUMENTS: tuple[Path, ...] = (
    VALIDATION_DIR / "phase1b_candidate_priors.md",
    VALIDATION_DIR / "phase1b_prior_calibration_protocol.md",
    VALIDATION_DIR / "phase1b_scenario_matrix.md",
    VALIDATION_DIR / "phase1b_preregistration.md",
)
ANALYSIS_CODE: tuple[Path, ...] = (
    Path(__file__).resolve(),
    REPO_ROOT / "backend" / "src" / "evoprobe" / "inference" / "combined.py",
)


@dataclass(frozen=True, slots=True)
class SplitConfig:
    split: Literal["calibration", "heldout"]
    population_size: int
    generations: int
    observation_generations: tuple[int, ...]
    baseline_sample_size: int
    sample_sizes: tuple[int, ...]
    seeds_per_scenario: int
    root_seed: int
    initial_states: tuple[tuple[str, InitialStateSpec], ...]
    strengths: dict[str, dict[str, tuple[float, ...]]]


CALIBRATION_CONFIG = SplitConfig(
    split="calibration",
    population_size=40,
    generations=50,
    observation_generations=(5, 10, 15, 20, 25, 30, 35, 40, 45),
    baseline_sample_size=25,
    sample_sizes=(10, 30),
    seeds_per_scenario=25,
    root_seed=CALIBRATION_ROOT_SEED,
    initial_states=(
        ("fixed20", InitialStateSpec(kind="fixed", fixed_fraction=0.20)),
        (
            "beta30c20",
            InitialStateSpec(kind="beta_binomial", beta_alpha=6.0, beta_beta=14.0),
        ),
    ),
    strengths={
        "weak": {
            "mutation": (0.01, 0.01),
            "migration": (0.05, 0.80),
            "selection": (0.01,),
        },
        "strong": {
            "mutation": (0.02, 0.02),
            "migration": (0.10, 0.80),
            "selection": (0.03,),
        },
    },
)
HELDOUT_CONFIG = SplitConfig(
    split="heldout",
    population_size=60,
    generations=55,
    observation_generations=(4, 9, 14, 19, 24, 29, 34, 39, 44, 49),
    baseline_sample_size=30,
    sample_sizes=(15, 40),
    seeds_per_scenario=30,
    root_seed=HELDOUT_ROOT_SEED,
    initial_states=(
        ("fixed35", InitialStateSpec(kind="fixed", fixed_fraction=0.35)),
        (
            "beta25c8",
            InitialStateSpec(kind="beta_binomial", beta_alpha=2.0, beta_beta=6.0),
        ),
    ),
    strengths={
        "weak": {
            "mutation": (0.015, 0.015),
            "migration": (0.075, 0.65),
            "selection": (0.02,),
        },
        "strong": {
            "mutation": (0.03, 0.03),
            "migration": (0.15, 0.85),
            "selection": (0.04,),
        },
    },
)
SPLITS = {"calibration": CALIBRATION_CONFIG, "heldout": HELDOUT_CONFIG}


@dataclass(frozen=True, slots=True)
class Phase1bScenario:
    scenario_id: str
    split: Literal["calibration", "heldout"]
    family: Literal["factorial", "confounded"]
    pattern: str
    strength: str
    initial_label: str
    initial_state: InitialStateSpec
    sample_size: int
    parameters: CombinedParameterization
    expected_active: tuple[str, ...]
    confounder_parameters: CombinedParameterization | None
    seeds: tuple[int, ...]
    config: SplitConfig
    confound_id: str | None = None
    purpose: str | None = None

    @property
    def spec(self) -> ScenarioSpec:
        return ScenarioSpec(
            name=self.scenario_id,
            description=self.purpose or self.scenario_id,
            parameters=self.parameters,
            initial_state=self.initial_state,
            expected_active=self.expected_active,
            confounding_parameters=self.confounder_parameters,
            seeds=self.seeds,
        )

    @property
    def active_parameter_names(self) -> tuple[str, ...]:
        return _active_parameter_names(self.parameters)

    @property
    def signature_bits(self) -> str:
        return pattern_bits(self.expected_active)


def pattern_bits(expected_active: tuple[str, ...]) -> str:
    return "".join("1" if process in expected_active else "0" for process in PROCESS_NAMES)


def _parameters_for(
    active: tuple[str, ...],
    strength: str,
    config: SplitConfig,
) -> CombinedParameterization:
    if strength == "none":
        return CombinedParameterization()
    values = config.strengths[strength]
    mutation = values["mutation"] if "mutation" in active else (0.0, 0.0)
    migration = values["migration"] if "migration" in active else (0.0, 0.0)
    selection = values["selection"][0] if "selection" in active else 0.0
    return CombinedParameterization(
        selection_coefficient=selection,
        forward_mutation_rate=mutation[0],
        backward_mutation_rate=mutation[1],
        migration_rate=migration[0],
        source_frequency=migration[1],
    )


def _confounded_parameters(
    confound_id: str,
    config: SplitConfig,
) -> tuple[CombinedParameterization, CombinedParameterization, InitialStateSpec, tuple[str, ...]]:
    initial = {label: spec for label, spec in config.initial_states}
    if confound_id == "cf_sel_mig":
        return (
            _parameters_for(("selection",), "strong", config),
            _parameters_for(("migration",), "weak", config),
            initial["fixed20"] if config.split == "calibration" else initial["fixed35"],
            ("selection",),
        )
    if confound_id == "cf_sel_mut":
        mutation = _parameters_for(("mutation",), "weak", config)
        return (
            _parameters_for(("selection",), "strong", config),
            CombinedParameterization(
                forward_mutation_rate=mutation.forward_mutation_rate,
                backward_mutation_rate=0.0,
            ),
            initial["fixed20"] if config.split == "calibration" else initial["fixed35"],
            ("selection",),
        )
    if confound_id == "cf_mut_mig":
        return (
            _parameters_for(
                ("mutation",),
                "strong" if config.split == "heldout" else "weak",
                config,
            ),
            _parameters_for(("migration",), "weak", config),
            initial["fixed20"] if config.split == "calibration" else initial["fixed35"],
            ("mutation",),
        )
    if confound_id == "cf_standing_mut":
        mutation = _parameters_for(("mutation",), "weak", config)
        return (
            CombinedParameterization(),
            CombinedParameterization(
                forward_mutation_rate=mutation.forward_mutation_rate,
                backward_mutation_rate=0.0,
            ),
            initial["beta30c20"] if config.split == "calibration" else initial["beta25c8"],
            (),
        )
    if confound_id == "cf_weak_sel_drift":
        return (
            _parameters_for(("selection",), "weak", config),
            CombinedParameterization(),
            initial["fixed20"] if config.split == "calibration" else initial["fixed35"],
            ("selection",),
        )
    if confound_id == "cf_weak_mig_drift":
        migration = _parameters_for(("migration",), "weak", config)
        confounder_frequency = 0.40 if config.split == "calibration" else 0.55
        return (
            CombinedParameterization(
                migration_rate=migration.migration_rate,
                source_frequency=confounder_frequency,
            ),
            CombinedParameterization(),
            initial["fixed20"] if config.split == "calibration" else initial["fixed35"],
            ("migration",),
        )
    if confound_id == "cf_neg_sel_drift":
        selection = config.strengths["strong"]["selection"][0]
        return (
            CombinedParameterization(selection_coefficient=-selection),
            CombinedParameterization(),
            initial["fixed20"] if config.split == "calibration" else initial["fixed35"],
            ("selection",),
        )
    raise ValueError(f"unknown confounded scenario: {confound_id}")


def _seeds(config: SplitConfig, scenario_id: str) -> tuple[int, ...]:
    return tuple(
        derive_seed(
            config.root_seed,
            PROTOCOL_ID,
            config.split,
            scenario_id,
            replicate_index,
        )
        for replicate_index in range(config.seeds_per_scenario)
    )


def build_scenarios(config: SplitConfig) -> tuple[Phase1bScenario, ...]:
    scenarios: list[Phase1bScenario] = []
    prefix = "cal" if config.split == "calibration" else "held"
    for pattern in PATTERN_BITS:
        active = PATTERN_ACTIVE[pattern]
        strengths = ("none",) if pattern == "000" else ("weak", "strong")
        for strength in strengths:
            for initial_label, initial_state in config.initial_states:
                for sample_size in config.sample_sizes:
                    scenario_id = (
                        f"{prefix}-f-{pattern}-{strength}-{initial_label}-n{sample_size}"
                    )
                    scenarios.append(
                        Phase1bScenario(
                            scenario_id=scenario_id,
                            split=config.split,
                            family="factorial",
                            pattern=pattern,
                            strength=strength,
                            initial_label=initial_label,
                            initial_state=initial_state,
                            sample_size=sample_size,
                            parameters=_parameters_for(active, strength, config),
                            expected_active=active,
                            confounder_parameters=None,
                            seeds=_seeds(config, scenario_id),
                            config=config,
                        )
                    )
    for confound_id, _pattern, purpose in CONFOUNDED_CASES:
        parameters, confounder, initial_state, active = _confounded_parameters(
            confound_id, config
        )
        for sample_size in config.sample_sizes:
            scenario_id = f"{prefix}-c-{confound_id}-n{sample_size}"
            scenarios.append(
                Phase1bScenario(
                    scenario_id=scenario_id,
                    split=config.split,
                    family="confounded",
                    pattern=pattern_bits(active),
                    strength="mixed",
                    initial_label=(
                        "fixed20"
                        if initial_state.kind == "fixed" and config.split == "calibration"
                        else "beta30c20"
                        if initial_state.kind == "beta_binomial"
                        and config.split == "calibration"
                        else "fixed35"
                        if initial_state.kind == "fixed"
                        else "beta25c8"
                    ),
                    initial_state=initial_state,
                    sample_size=sample_size,
                    parameters=parameters,
                    expected_active=active,
                    confounder_parameters=confounder,
                    seeds=_seeds(config, scenario_id),
                    config=config,
                    confound_id=confound_id,
                    purpose=purpose,
                )
            )
    return tuple(scenarios)


def _scenario_payload(scenario: Phase1bScenario) -> dict[str, object]:
    return {
        "scenario_id": scenario.scenario_id,
        "split": scenario.split,
        "family": scenario.family,
        "pattern": scenario.pattern,
        "strength": scenario.strength,
        "initial_label": scenario.initial_label,
        "initial_state": asdict(scenario.initial_state),
        "sample_size": scenario.sample_size,
        "population_size": scenario.config.population_size,
        "generations": scenario.config.generations,
        "observation_generations": list(scenario.config.observation_generations),
        "baseline_sample_size": scenario.config.baseline_sample_size,
        "parameters": asdict(scenario.parameters),
        "expected_active": list(scenario.expected_active),
        "confounding_parameters": (
            asdict(scenario.confounder_parameters)
            if scenario.confounder_parameters is not None
            else None
        ),
        "confound_id": scenario.confound_id,
        "purpose": scenario.purpose,
        "seeds": list(scenario.seeds),
    }


def _manifest_payload() -> dict[str, object]:
    splits: dict[str, object] = {}
    for split, config in SPLITS.items():
        scenarios = build_scenarios(config)
        splits[split] = {
            "root_seed": config.root_seed,
            "seeds_per_scenario": config.seeds_per_scenario,
            "population_size": config.population_size,
            "generations": config.generations,
            "observation_generations": list(config.observation_generations),
            "baseline_sample_size": config.baseline_sample_size,
            "sample_sizes": list(config.sample_sizes),
            "scenario_count": len(scenarios),
            "replicate_count": sum(len(item.seeds) for item in scenarios),
            "scenarios": [_scenario_payload(item) for item in scenarios],
        }
    return {
        "protocol": PROTOCOL_ID,
        "model_version": MODEL_VERSION,
        "provenance": PROVENANCE,
        "activation_threshold": ACTIVATION_THRESHOLD,
        "rate_interval_level": RATE_LEVEL,
        "coverage_interval_level": COVERAGE_LEVEL,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "candidate_ids": list(CANDIDATE_IDS),
        "eligible_candidate_ids": list(ELIGIBLE_CANDIDATE_IDS),
        "splits": splits,
    }


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _manifest_hash() -> str:
    return _sha256_text(_canonical_json(_manifest_payload()))


def _code_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(REPO_ROOT)): _sha256_file(path) for path in ANALYSIS_CODE
    }


def _document_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(REPO_ROOT)): _sha256_file(path)
        for path in PROTOCOL_DOCUMENTS
    }


def _lock_payload() -> dict[str, object]:
    return {
        "protocol": PROTOCOL_ID,
        "model_version": MODEL_VERSION,
        "status": "prepared",
        "created_at": datetime.now(UTC).isoformat(),
        "scenario_manifest_sha256": _manifest_hash(),
        "code_sha256": _code_hashes(),
        "document_sha256": _document_hashes(),
    }


def _check_lock_integrity(lock: dict[str, object]) -> None:
    if lock.get("scenario_manifest_sha256") != _manifest_hash():
        raise RuntimeError("scenario manifest hash does not match the current protocol")
    if lock.get("code_sha256") != _code_hashes():
        raise RuntimeError("analysis code changed after the protocol lock was created")
    if lock.get("document_sha256") != _document_hashes():
        raise RuntimeError("protocol documents changed after the protocol lock was created")
    predictive_hash = lock.get("prior_predictive_sha256")
    if predictive_hash is not None and predictive_hash != _sha256_file(
        PRIOR_PREDICTIVE_PATH
    ):
        raise RuntimeError("prior-predictive checks changed after the protocol lock")


def prior_predictive_checks(draws: int = 200) -> dict[str, object]:
    config = CALIBRATION_CONFIG
    grid = combined_parameter_grid()
    baseline = WrightFisherConfig.haploid(config.population_size)
    m = baseline.allele_copy_count
    results: dict[str, object] = {}
    for candidate in CANDIDATE_IDS:
        prior = combined_candidate_prior(candidate, grid=grid)
        weights = np.asarray([prior[item] for item in grid], dtype=np.float64)
        rng = make_rng(
            CALIBRATION_ROOT_SEED, PROTOCOL_ID, "prior_predictive", candidate
        )
        indices = rng.choice(len(grid), size=draws, p=weights)
        final_frequencies: list[float] = []
        final_boundary: list[bool] = []
        observed_frequencies: list[float] = []
        for draw, index in enumerate(indices):
            parameterization = grid[int(index)]
            initial_label, initial_spec = config.initial_states[
                draw % len(config.initial_states)
            ]
            del initial_label
            if initial_spec.kind == "fixed":
                copies = int(round(initial_spec.fixed_fraction * m))
                initial_distribution = point_mass_initial_state(m, copies)
            else:
                initial_distribution = beta_binomial_initial_state(
                    m, initial_spec.beta_alpha, initial_spec.beta_beta
                )
            initial_copies = sample_initial_copies(initial_distribution, m, rng)
            trajectory = simulate_combined(
                _config_for(parameterization, baseline),
                initial_copies,
                config.generations,
                rng,
            )
            final_copies = int(trajectory[-1])
            final_frequencies.append(final_copies / m)
            final_boundary.append(final_copies in (0, m))
            observed_frequencies.append(
                rng.binomial(config.baseline_sample_size, final_copies / m)
                / config.baseline_sample_size
            )
        pattern_probabilities = {
            bits: float(weights[cache_mask].sum())
            for bits, cache_mask in {
                bits: np.asarray(
                    [
                        "".join(
                            "1" if active else "0" for active in _signature(item)
                        )
                        == bits
                        for item in grid
                    ],
                    dtype=np.bool_,
                )
                for bits in PATTERN_BITS
            }.items()
        }
        k_distribution: dict[str, float] = {}
        for bits, probability in pattern_probabilities.items():
            key = str(bits.count("1"))
            k_distribution[key] = k_distribution.get(key, 0.0) + probability
        results[candidate] = {
            "weight_sum": float(weights.sum()),
            "minimum_weight": float(np.min(weights)),
            "pattern_probabilities": pattern_probabilities,
            "mechanism_probabilities": {
                process: float(
                    weights[
                        np.asarray(
                            [
                                getattr(item, f"{process}_active")
                                for item in grid
                            ],
                            dtype=np.bool_,
                        )
                    ].sum()
                )
                for process in PROCESS_NAMES
            },
            "active_count_distribution": k_distribution,
            "predictive_draws": draws,
            "predictive_final_frequency_mean": float(np.mean(final_frequencies)),
            "predictive_final_boundary_probability": float(np.mean(final_boundary)),
            "predictive_observation_frequency_mean": float(
                np.mean(observed_frequencies)
            ),
        }
    return {
        "protocol": PROTOCOL_ID,
        "model_version": MODEL_VERSION,
        "provenance": PROVENANCE,
        "seed": CALIBRATION_ROOT_SEED,
        "draws": draws,
        "candidates": results,
    }


def prepare(force: bool = False) -> dict[str, object]:
    if LOCK_PATH.exists() and not force:
        existing = _load_json(LOCK_PATH)
        if existing.get("status") != "prepared":
            raise RuntimeError(
                "protocol lock already advanced; refusing to overwrite without --force"
            )
    payload = _manifest_payload()
    _write_json(MANIFEST_PATH, payload)
    seed_payload = {
        "protocol": PROTOCOL_ID,
        "scenario_manifest_sha256": _sha256_text(_canonical_json(payload)),
        "splits": {
            split: {
                scenario["scenario_id"]: scenario["seeds"]
                for scenario in payload["splits"][split]["scenarios"]  # type: ignore[index]
            }
            for split in SPLITS
        },
    }
    _write_json(SEED_MANIFEST_PATH, seed_payload)
    predictive = prior_predictive_checks()
    _write_json(PRIOR_PREDICTIVE_PATH, predictive)
    lock = _lock_payload()
    lock["prior_predictive_sha256"] = _sha256_file(PRIOR_PREDICTIVE_PATH)
    _write_json(LOCK_PATH, lock)
    split_payloads = cast(dict[str, dict[str, object]], payload["splits"])
    return {
        "manifest": str(MANIFEST_PATH),
        "seed_manifest": str(SEED_MANIFEST_PATH),
        "prior_predictive_checks": str(PRIOR_PREDICTIVE_PATH),
        "lock": str(LOCK_PATH),
        "scenario_manifest_sha256": lock["scenario_manifest_sha256"],
        "counts": {
            split: {
                "scenarios": split_payloads[split]["scenario_count"],
                "replicates": split_payloads[split]["replicate_count"],
            }
            for split in SPLITS
        },
    }


def _load_locked_manifest() -> dict[str, object]:
    if not LOCK_PATH.exists() or not MANIFEST_PATH.exists():
        raise RuntimeError("run the prepare stage first")
    lock = _load_json(LOCK_PATH)
    _check_lock_integrity(lock)
    manifest = _load_json(MANIFEST_PATH)
    if _sha256_text(_canonical_json(manifest)) != lock["scenario_manifest_sha256"]:
        raise RuntimeError("scenario manifest file is not the locked manifest")
    return manifest


def _scenario_from_payload(payload: dict[str, object], config: SplitConfig) -> Phase1bScenario:
    initial_state_payload = cast(dict[str, object], payload["initial_state"])
    parameters_payload = cast(dict[str, float], payload["parameters"])
    expected_active = tuple(cast(list[str], payload["expected_active"]))
    seeds = tuple(int(seed) for seed in cast(list[int], payload["seeds"]))
    confounder_payload = payload["confounding_parameters"]
    return Phase1bScenario(
        scenario_id=str(payload["scenario_id"]),
        split=config.split,
        family=cast(Literal["factorial", "confounded"], payload["family"]),
        pattern=str(payload["pattern"]),
        strength=str(payload["strength"]),
        initial_label=str(payload["initial_label"]),
        initial_state=InitialStateSpec(**initial_state_payload),  # type: ignore[arg-type]
        sample_size=int(cast(int, payload["sample_size"])),
        parameters=CombinedParameterization(**parameters_payload),
        expected_active=expected_active,
        confounder_parameters=(
            CombinedParameterization(**cast(dict[str, float], confounder_payload))
            if confounder_payload is not None
            else None
        ),
        seeds=seeds,
        config=config,
        confound_id=(
            str(payload["confound_id"]) if payload["confound_id"] is not None else None
        ),
        purpose=str(payload["purpose"]) if payload["purpose"] is not None else None,
    )


def _scenarios_from_manifest(
    manifest: dict[str, object], split: Literal["calibration", "heldout"]
) -> tuple[Phase1bScenario, ...]:
    config = SPLITS[split]
    entries = manifest["splits"][split]["scenarios"]  # type: ignore[index]
    return tuple(_scenario_from_payload(entry, config) for entry in entries)


def _config_for(
    parameterization: CombinedParameterization,
    baseline: WrightFisherConfig,
) -> CombinedConfig:
    return CombinedConfig(
        baseline=baseline,
        selection_coefficient=parameterization.selection_coefficient,
        forward_mutation_rate=parameterization.forward_mutation_rate,
        backward_mutation_rate=parameterization.backward_mutation_rate,
        migration_rate=parameterization.migration_rate,
        source_frequency=parameterization.source_frequency,
    )


@dataclass
class SplitCache:
    config: SplitConfig
    grid: tuple[CombinedParameterization, ...]
    baseline: WrightFisherConfig
    powers_by_gap: dict[int, NDArray[np.float64]]
    prior_vectors: dict[str, NDArray[np.float64]]
    mechanism_masks: dict[str, NDArray[np.bool_]]
    signature_masks: dict[str, NDArray[np.bool_]]
    parameter_masks: dict[str, dict[float, NDArray[np.bool_]]]
    parameter_values: dict[str, tuple[float, ...]]
    emission_cache: dict[tuple[int, int], NDArray[np.float64]]

    @classmethod
    def build(cls, config: SplitConfig) -> SplitCache:
        grid = combined_parameter_grid()
        baseline = WrightFisherConfig.haploid(config.population_size)
        gaps = set(config.observation_generations)
        gaps.update(
            later - earlier
            for earlier, later in zip(
                config.observation_generations,
                config.observation_generations[1:],
                strict=False,
            )
        )
        powers = {
            gap: np.stack(
                [
                    np.linalg.matrix_power(
                        combined_transition_matrix(_config_for(item, baseline)), gap
                    )
                    for item in grid
                ]
            )
            for gap in sorted(gaps)
        }
        prior_vectors = {
            candidate: np.asarray(
                [combined_candidate_prior(candidate, grid=grid)[item] for item in grid],
                dtype=np.float64,
            )
            for candidate in CANDIDATE_IDS
        }
        mechanism_masks = {
            process: np.asarray(
                [
                    getattr(item, f"{process}_active")
                    for item in grid
                ],
                dtype=np.bool_,
            )
            for process in PROCESS_NAMES
        }
        signature_masks = {
            bits: np.asarray(
                [
                    "".join(
                        "1" if active else "0" for active in _signature(item)
                    )
                    == bits
                    for item in grid
                ],
                dtype=np.bool_,
            )
            for bits in PATTERN_BITS
        }
        parameter_values = {
            parameter: tuple(sorted({getattr(item, parameter) for item in grid}))
            for parameter in PARAMETER_NAMES
        }
        parameter_masks = {
            parameter: {
                value: np.asarray(
                    [getattr(item, parameter) == value for item in grid],
                    dtype=np.bool_,
                )
                for value in values
            }
            for parameter, values in parameter_values.items()
        }
        return cls(
            config=config,
            grid=grid,
            baseline=baseline,
            powers_by_gap=powers,
            prior_vectors=prior_vectors,
            mechanism_masks=mechanism_masks,
            signature_masks=signature_masks,
            parameter_masks=parameter_masks,
            parameter_values=parameter_values,
            emission_cache={},
        )

    @property
    def m(self) -> int:
        return self.baseline.allele_copy_count

    def emission(self, sample_size: int, focal_count: int) -> NDArray[np.float64]:
        key = (sample_size, focal_count)
        if key not in self.emission_cache:
            self.emission_cache[key] = np.asarray(
                [
                    binomial_log_pmf(focal_count, sample_size, copies / self.m)
                    for copies in range(self.m + 1)
                ],
                dtype=np.float64,
            )
        return self.emission_cache[key]

    def log_evidence(
        self,
        series: ObservationSeries,
        initial_distribution: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        count = len(self.grid)
        alpha = np.tile(
            np.asarray(initial_distribution, dtype=np.float64), (count, 1)
        )
        alpha /= alpha.sum(axis=1, keepdims=True)
        log_likelihood = np.zeros(count, dtype=np.float64)
        previous_generation = 0
        for observation in series.observations:
            gap = observation.generation - previous_generation
            if gap > 0:
                if gap not in self.powers_by_gap:
                    self.powers_by_gap[gap] = np.stack(
                        [
                            np.linalg.matrix_power(
                                combined_transition_matrix(
                                    _config_for(item, self.baseline)
                                ),
                                gap,
                            )
                            for item in self.grid
                        ]
                    )
                alpha = np.einsum(
                    "gi,gij->gj",
                    alpha,
                    self.powers_by_gap[gap],
                    optimize=True,
                )
            emission = self.emission(observation.sample_size, observation.focal_count)
            maximum = float(np.max(emission))
            if maximum == -math.inf:
                return np.full(count, -math.inf, dtype=np.float64)
            alpha *= np.exp(emission - maximum)
            totals = alpha.sum(axis=1)
            zero = totals <= 0.0
            if np.any(zero):
                log_likelihood[zero] = -math.inf
                totals = np.where(zero, 1.0, totals)
            with np.errstate(divide="ignore"):
                log_likelihood += np.log(totals) + maximum
            alpha /= totals[:, None]
            if np.any(zero):
                alpha[zero] = 1.0 / (self.m + 1)
            previous_generation = observation.generation
        return log_likelihood

    def posterior(self, log_evidence: NDArray[np.float64], candidate: str) -> NDArray[np.float64]:
        prior = self.prior_vectors[candidate]
        with np.errstate(divide="ignore"):
            log_joint = np.log(prior) + log_evidence
        maximum = float(np.max(log_joint))
        if maximum == -math.inf:
            raise ValueError("all combined parameterizations have zero marginal likelihood")
        weights = np.exp(log_joint - maximum)
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("posterior has zero total mass")
        return weights / total

    def signature_mass(self, posterior: NDArray[np.float64], bits: str) -> float:
        return float(posterior[self.signature_masks[bits]].sum())

    def mechanism_probabilities(
        self, posterior: NDArray[np.float64]
    ) -> dict[str, float]:
        return {
            process: float(posterior[self.mechanism_masks[process]].sum())
            for process in PROCESS_NAMES
        }

    def marginals(self, posterior: NDArray[np.float64]) -> dict[str, dict[float, float]]:
        return {
            parameter: {
                value: float(posterior[self.parameter_masks[parameter][value]].sum())
                for value in self.parameter_values[parameter]
            }
            for parameter in PARAMETER_NAMES
        }


def _json_float(value: float) -> float:
    return float(value)


def _evaluate_candidate(
    scenario: Phase1bScenario,
    cache: SplitCache,
    posterior: NDArray[np.float64],
    confounder_trajectory_difference: float | None,
) -> dict[str, object]:
    mechanism_probabilities = cache.mechanism_probabilities(posterior)
    false_positives = [
        process
        for process in PROCESS_NAMES
        if process not in scenario.expected_active
        and mechanism_probabilities[process] >= ACTIVATION_THRESHOLD
    ]
    false_negatives = [
        process
        for process in PROCESS_NAMES
        if process in scenario.expected_active
        and mechanism_probabilities[process] < ACTIVATION_THRESHOLD
    ]
    marginals = cache.marginals(posterior)
    intervals: dict[str, list[float]] = {}
    coverage: dict[str, bool] = {}
    nearest_mass: dict[str, float] = {}
    for parameter in PARAMETER_NAMES:
        marginal = marginals[parameter]
        true_value = getattr(scenario.parameters, parameter)
        nearest = min(marginal, key=lambda value: abs(value - true_value))
        nearest_mass[parameter] = _json_float(marginal[nearest])
        interval = _credible_interval(marginal, level=COVERAGE_LEVEL)
        intervals[parameter] = [_json_float(interval[0]), _json_float(interval[1])]
        coverage[parameter] = bool(interval[0] <= true_value <= interval[1])
    active_names = scenario.active_parameter_names
    projected = _project_parameterization(scenario.parameters, cache.grid)
    entropy = -sum(
        float(weight) * math.log(float(weight))
        for weight in posterior
        if weight > 0.0
    )
    true_signature = cache.signature_mass(posterior, scenario.signature_bits)
    return {
        "mechanism_probabilities": mechanism_probabilities,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "credible_intervals": intervals,
        "coverage": coverage,
        "nearest_marginal_mass": nearest_mass,
        "active_coverage": {name: coverage[name] for name in active_names},
        "all_active_covered": all(coverage[name] for name in active_names),
        "joint_recovery_posterior": float(
            posterior[cache.grid.index(projected)]
        ),
        "projected_parameters": asdict(projected),
        "true_signature_posterior": true_signature,
        "confounder_signature_posterior": None,
        "confounder_trajectory_max_abs_difference": confounder_trajectory_difference,
        "all_off_posterior": float(posterior[cache.signature_masks["000"]].sum()),
        "max_posterior": float(np.max(posterior)),
        "posterior_entropy": float(entropy),
        "effective_parameterizations": float(math.exp(entropy)),
    }


def _confounder_bits(scenario: Phase1bScenario) -> str:
    parameterization = scenario.confounder_parameters
    if parameterization is None:
        return "000"
    return pattern_bits(
        tuple(
            process
            for process, active in (
                ("mutation", parameterization.mutation_active),
                ("migration", parameterization.migration_active),
                ("selection", parameterization.selection_active),
            )
            if active
        )
    )


def _replicate_payload(
    scenario: Phase1bScenario,
    seed: int,
    replicate_index: int,
    dataset: ScenarioDataset,
    candidates: dict[str, dict[str, object]],
) -> dict[str, object]:
    return {
        "scenario_id": scenario.scenario_id,
        "split": scenario.split,
        "family": scenario.family,
        "pattern": scenario.pattern,
        "strength": scenario.strength,
        "initial_label": scenario.initial_label,
        "sample_size": scenario.sample_size,
        "replicate_index": replicate_index,
        "seed": seed,
        "true_parameters": asdict(scenario.parameters),
        "expected_active": list(scenario.expected_active),
        "data": {
            "initial_copies": int(dataset.initial_copies),
            "baseline_focal_count": int(dataset.baseline_focal_count),
            "baseline_sample_size": int(dataset.baseline_sample_size),
            "observations": [
                {
                    "generation": int(observation.generation),
                    "focal_count": int(observation.focal_count),
                    "sample_size": int(observation.sample_size),
                }
                for observation in dataset.observations
            ],
        },
        "candidates": candidates,
    }


def run_split(
    split: Literal["calibration", "heldout"],
    candidates: tuple[str, ...],
    *,
    progress: bool = True,
) -> list[dict[str, object]]:
    manifest = _load_locked_manifest()
    scenarios = _scenarios_from_manifest(manifest, split)
    cache = SplitCache.build(SPLITS[split])
    total = sum(len(scenario.seeds) for scenario in scenarios)
    completed = 0
    records: list[dict[str, object]] = []
    for scenario in scenarios:
        for replicate_index, seed in enumerate(scenario.seeds):
            dataset = simulate_scenario(
                scenario.spec,
                seed,
                population_size=scenario.config.population_size,
                generations=scenario.config.generations,
                observation_generations=scenario.config.observation_generations,
                sample_size=scenario.sample_size,
                baseline_sample_size=scenario.config.baseline_sample_size,
            )
            log_evidence = cache.log_evidence(
                dataset.series, dataset.inference_initial_distribution
            )
            initial_mean = initial_state_summary(
                dataset.initial_distribution, cache.m
            ).mean_frequency
            true_trajectory = _deterministic_trajectory(
                scenario.parameters,
                initial_mean,
                scenario.config.generations,
            )
            confounder_difference = None
            if scenario.confounder_parameters is not None:
                confounder_trajectory = _deterministic_trajectory(
                    scenario.confounder_parameters,
                    initial_mean,
                    scenario.config.generations,
                )
                confounder_difference = float(
                    np.max(np.abs(true_trajectory - confounder_trajectory))
                )
            candidate_payloads: dict[str, dict[str, object]] = {}
            for candidate in candidates:
                posterior = cache.posterior(log_evidence, candidate)
                payload = _evaluate_candidate(
                    scenario, cache, posterior, confounder_difference
                )
                if scenario.confounder_parameters is not None:
                    payload["confounder_signature_posterior"] = cache.signature_mass(
                        posterior, _confounder_bits(scenario)
                    )
                candidate_payloads[candidate] = payload
            records.append(
                _replicate_payload(
                    scenario,
                    seed,
                    replicate_index,
                    dataset,
                    candidate_payloads,
                )
            )
            completed += 1
            if progress and completed % 100 == 0:
                print(f"{split}: {completed}/{total} replicates", flush=True)
    return records


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_prefix = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    prefix = math.exp(log_prefix)
    if x < (a + 1.0) / (a + b + 2.0):
        return prefix * _beta_continued_fraction(a, b, x) / a
    return 1.0 - prefix * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    maximum_iterations = 200
    epsilon = 3.0e-14
    tiny = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, maximum_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _beta_quantile(probability: float, a: float, b: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be between 0 and 1")
    low = 0.0
    high = 1.0
    for _ in range(100):
        middle = (low + high) / 2.0
        if _regularized_incomplete_beta(middle, a, b) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def clopper_pearson(
    successes: int,
    trials: int,
    *,
    level: float = RATE_LEVEL,
) -> tuple[float, float]:
    """Exact binomial interval; returns (0, 1) for an empty denominator."""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("successes must be between 0 and trials")
    if trials == 0:
        return 0.0, 1.0
    tail = (1.0 - level) / 2.0
    lower = (
        0.0
        if successes == 0
        else _beta_quantile(tail, successes, trials - successes + 1)
    )
    upper = (
        1.0
        if successes == trials
        else _beta_quantile(1.0 - tail, successes + 1, trials - successes)
    )
    return lower, upper


def _binary_counts(probabilities: NDArray[np.float64], labels: NDArray[np.int_]) -> dict[str, int]:
    predicted = probabilities >= ACTIVATION_THRESHOLD
    positive = labels == 1
    return {
        "tp": int(np.sum(predicted & positive)),
        "fp": int(np.sum(predicted & ~positive)),
        "tn": int(np.sum(~predicted & ~positive)),
        "fn": int(np.sum(~predicted & positive)),
    }


def _rate_metric(successes: int, trials: int) -> dict[str, object]:
    lower, upper = clopper_pearson(successes, trials)
    return {
        "successes": successes,
        "trials": trials,
        "point": successes / trials if trials else None,
        "lower": lower,
        "upper": upper,
    }


def _binary_metrics(
    probabilities: NDArray[np.float64],
    labels: NDArray[np.int_],
) -> dict[str, dict[str, object]]:
    counts = _binary_counts(probabilities, labels)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    return {
        "precision": _rate_metric(tp, tp + fp),
        "recall": _rate_metric(tp, tp + fn),
        "false_positive_rate": _rate_metric(fp, fp + tn),
        "false_negative_rate": _rate_metric(fn, fn + tp),
    }


def _auroc_rows(
    probabilities: NDArray[np.float64],
    labels: NDArray[np.int_],
) -> NDArray[np.float64]:
    rows_count, columns = probabilities.shape
    order = np.argsort(probabilities, axis=1, kind="mergesort")
    sorted_probabilities = np.take_along_axis(probabilities, order, axis=1)
    sorted_labels = np.take_along_axis(labels, order, axis=1).astype(np.int64)
    rows = np.repeat(np.arange(rows_count), columns)
    flat_probabilities = sorted_probabilities.ravel()
    flat_labels = sorted_labels.ravel()
    change = np.empty(flat_probabilities.shape, dtype=np.bool_)
    change[0] = True
    change[1:] = (flat_probabilities[1:] != flat_probabilities[:-1]) | (
        rows[1:] != rows[:-1]
    )
    starts = np.flatnonzero(change)
    sizes = np.diff(np.append(starts, flat_probabilities.size))
    negatives = np.add.reduceat(1 - flat_labels, starts)
    negatives_before = np.concatenate(([0], np.cumsum(negatives)[:-1]))
    negatives_per_row = np.bincount(
        rows, weights=1 - flat_labels, minlength=rows_count
    )
    negatives_before_row = np.concatenate(
        ([0], np.cumsum(negatives_per_row)[:-1])
    )
    group_ids = np.repeat(np.arange(starts.size), sizes)
    contributions = flat_labels * (
        negatives_before[group_ids]
        - negatives_before_row[rows]
        + 0.5 * negatives[group_ids]
    )
    positive_counts = np.bincount(rows, weights=flat_labels, minlength=rows_count)
    negative_counts = columns - positive_counts
    denominators = positive_counts * negative_counts
    return np.asarray(
        np.divide(
            np.bincount(rows, weights=contributions, minlength=rows_count),
            denominators,
            out=np.full(rows_count, np.nan, dtype=np.float64),
            where=denominators > 0,
        ),
        dtype=np.float64,
    )


def _proper_scores(
    probabilities: NDArray[np.float64],
    labels: NDArray[np.int_],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    clipped = np.clip(probabilities, 1.0e-12, 1.0 - 1.0e-12)
    brier = np.mean((probabilities - labels) ** 2, axis=1)
    log_loss = -np.mean(
        labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped), axis=1
    )
    bins = np.minimum((probabilities * 5.0).astype(np.int64), 4)
    ece = np.zeros(probabilities.shape[0], dtype=np.float64)
    for bin_index in range(5):
        mask = bins == bin_index
        counts = mask.sum(axis=1)
        safe_counts = np.where(counts == 0, 1, counts)
        confidence = np.where(
            counts == 0, 0.0, (probabilities * mask).sum(axis=1) / safe_counts
        )
        accuracy = np.where(
            counts == 0, 0.0, (labels * mask).sum(axis=1) / safe_counts
        )
        ece += counts / probabilities.shape[1] * np.abs(confidence - accuracy)
    auroc = _auroc_rows(probabilities, labels)
    return brier, log_loss, ece, auroc


def _percentile_interval(values: NDArray[np.float64]) -> tuple[float, float] | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    lower, upper = np.percentile(finite, [2.5, 97.5])
    return float(lower), float(upper)


def _bootstrap_metrics(
    probabilities: NDArray[np.float64],
    labels: NDArray[np.int_],
    group_slices: list[NDArray[np.int64]],
    *,
    seed_stream: tuple[str | int, ...],
) -> dict[str, object]:
    rng = np.random.default_rng(derive_seed(BOOTSTRAP_SEED, "phase1b", *seed_stream))
    rows = BOOTSTRAP_REPLICATES
    boot_indices = np.empty((rows, probabilities.size), dtype=np.int64)
    position = 0
    for indices in group_slices:
        size = indices.size
        boot_indices[:, position : position + size] = indices[
            rng.integers(0, size, size=(rows, size))
        ]
        position += size
    precision_values: list[NDArray[np.float64]] = []
    brier_values: list[NDArray[np.float64]] = []
    log_loss_values: list[NDArray[np.float64]] = []
    ece_values: list[NDArray[np.float64]] = []
    auroc_values: list[NDArray[np.float64]] = []
    for start in range(0, rows, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, rows)
        indices = boot_indices[start:stop]
        boot_probabilities = probabilities[indices]
        boot_labels = labels[indices]
        predicted = boot_probabilities >= ACTIVATION_THRESHOLD
        true_positive = np.sum(predicted & (boot_labels == 1), axis=1)
        false_positive = np.sum(predicted & (boot_labels == 0), axis=1)
        denominator = true_positive + false_positive
        precision_values.append(
            np.divide(
                true_positive,
                denominator,
                out=np.full(true_positive.shape, np.nan),
                where=denominator > 0,
            )
        )
        brier, log_loss, ece, auroc = _proper_scores(
            boot_probabilities, boot_labels
        )
        brier_values.append(brier)
        log_loss_values.append(log_loss)
        ece_values.append(ece)
        auroc_values.append(auroc)
    precision = np.concatenate(precision_values)
    brier = np.concatenate(brier_values)
    log_loss = np.concatenate(log_loss_values)
    ece = np.concatenate(ece_values)
    auroc = np.concatenate(auroc_values)
    return {
        "precision": _percentile_interval(precision),
        "brier": _percentile_interval(brier),
        "log_loss": _percentile_interval(log_loss),
        "ece": _percentile_interval(ece),
        "auroc": _percentile_interval(auroc),
        "undefined_precision_replicates": int(np.sum(~np.isfinite(precision))),
    }


def _contiguous_groups(keys: list[str]) -> list[NDArray[np.int64]]:
    groups: list[NDArray[np.int64]] = []
    start = 0
    for index in range(1, len(keys) + 1):
        if index == len(keys) or keys[index] != keys[start]:
            groups.append(np.arange(start, index, dtype=np.int64))
            start = index
    return groups


def _active_parameters(expected_active: tuple[str, ...]) -> tuple[str, ...]:
    names: list[str] = []
    if "mutation" in expected_active:
        names.extend(("forward_mutation_rate", "backward_mutation_rate"))
    if "migration" in expected_active:
        names.extend(("migration_rate", "source_frequency"))
    if "selection" in expected_active:
        names.append("selection_coefficient")
    return tuple(names)


def _aggregate_candidate(
    records: list[dict[str, object]],
    candidate: str,
) -> dict[str, object]:
    main = [record for record in records if record["family"] == "factorial"]
    confounded = [record for record in records if record["family"] == "confounded"]
    scenario_ids = [str(record["scenario_id"]) for record in main]
    group_slices = _contiguous_groups(scenario_ids)
    mechanism_metrics: dict[str, object] = {}
    for process in PROCESS_NAMES:
        probabilities = np.asarray(
            [
                record["candidates"][candidate]["mechanism_probabilities"][process]  # type: ignore[index]
                for record in main
            ],
            dtype=np.float64,
        )
        labels = np.asarray(
            [
                1 if process in record["expected_active"] else 0  # type: ignore[operator]
                for record in main
            ],
            dtype=np.int_,
        )
        binary = _binary_metrics(probabilities, labels)
        brier, log_loss, ece, auroc = _proper_scores(
            probabilities[None, :], labels[None, :]
        )
        bootstrap = _bootstrap_metrics(
            probabilities,
            labels,
            group_slices,
            seed_stream=(candidate, process),
        )
        mechanism_metrics[process] = {
            **binary,
            "brier": {
                "point": float(brier[0]),
                "interval": bootstrap["brier"],
            },
            "log_loss": {
                "point": float(log_loss[0]),
                "interval": bootstrap["log_loss"],
            },
            "ece": {
                "point": float(ece[0]),
                "interval": bootstrap["ece"],
            },
            "auroc": {
                "point": float(auroc[0]) if np.isfinite(auroc[0]) else None,
                "interval": bootstrap["auroc"],
            },
            "bootstrap_precision_interval": bootstrap["precision"],
            "undefined_precision_bootstrap_replicates": bootstrap[
                "undefined_precision_replicates"
            ],
        }
    coverage_counts = {parameter: 0 for parameter in PARAMETER_NAMES}
    coverage_trials = {parameter: 0 for parameter in PARAMETER_NAMES}
    all_active_covered = 0
    for record in main:
        expected = tuple(cast(list[str], record["expected_active"]))
        candidate_payload = cast(
            dict[str, dict[str, object]], record["candidates"]
        )[candidate]
        coverage_payload = cast(dict[str, bool], candidate_payload["coverage"])
        for parameter in _active_parameters(expected):
            coverage_trials[parameter] += 1
            coverage_counts[parameter] += int(coverage_payload[parameter])
        all_active_covered += int(cast(bool, candidate_payload["all_active_covered"]))
    overall_coverage = sum(coverage_counts.values())
    overall_trials = sum(coverage_trials.values())
    coverage = {
        "overall": _rate_metric(overall_coverage, overall_trials),
        "all_active_replicate": _rate_metric(all_active_covered, len(main)),
        "by_parameter": {
            parameter: _rate_metric(coverage_counts[parameter], coverage_trials[parameter])
            for parameter in PARAMETER_NAMES
        },
    }
    confounded_summary: list[dict[str, object]] = []
    by_scenario: dict[str, list[dict[str, object]]] = {}
    for record in confounded:
        by_scenario.setdefault(str(record["scenario_id"]), []).append(record)
    for scenario_id, group in by_scenario.items():
        confounded_summary.append(
            {
                "scenario_id": scenario_id,
                "expected_active": group[0]["expected_active"],
                "mean_true_signature_posterior": float(
                    np.mean(
                        [
                            record["candidates"][candidate]["true_signature_posterior"]  # type: ignore[index]
                            for record in group
                        ]
                    )
                ),
                "mean_confounder_signature_posterior": float(
                    np.mean(
                        [
                            record["candidates"][candidate]["confounder_signature_posterior"]  # type: ignore[index]
                            for record in group
                        ]
                    )
                ),
                "mean_confounder_trajectory_max_abs_difference": float(
                    np.mean(
                        [
                            record["candidates"][candidate]["confounder_trajectory_max_abs_difference"]  # type: ignore[index]
                            for record in group
                        ]
                    )
                ),
                "mean_mechanism_probabilities": {
                    process: float(
                        np.mean(
                            [
                                record["candidates"][candidate]["mechanism_probabilities"][process]  # type: ignore[index]
                                for record in group
                            ]
                        )
                    )
                    for process in PROCESS_NAMES
                },
            }
        )
    return {
        "mechanism_metrics": mechanism_metrics,
        "coverage": coverage,
        "mean_true_signature_posterior": float(
            np.mean(
                [
                    record["candidates"][candidate]["true_signature_posterior"]  # type: ignore[index]
                    for record in main
                ]
            )
        ),
        "mean_joint_recovery_posterior": float(
            np.mean(
                [
                    record["candidates"][candidate]["joint_recovery_posterior"]  # type: ignore[index]
                    for record in main
                ]
            )
        ),
        "mean_max_posterior": float(
            np.mean(
                [
                    record["candidates"][candidate]["max_posterior"]  # type: ignore[index]
                    for record in main
                ]
            )
        ),
        "mean_effective_parameterizations": float(
            np.mean(
                [
                    record["candidates"][candidate]["effective_parameterizations"]  # type: ignore[index]
                    for record in main
                ]
            )
        ),
        "mean_all_off_posterior": float(
            np.mean(
                [
                    record["candidates"][candidate]["all_off_posterior"]  # type: ignore[index]
                    for record in main
                ]
            )
        ),
        "confounded": confounded_summary,
    }


def _threshold_checks(
    candidate_metrics: dict[str, object],
) -> tuple[bool, dict[str, object]]:
    checks: dict[str, object] = {}
    passed = True
    for process in PROCESS_NAMES:
        metrics = candidate_metrics["mechanism_metrics"][process]  # type: ignore[index]
        precision = metrics["precision"]
        recall = metrics["recall"]
        false_positive_rate = metrics["false_positive_rate"]
        false_negative_rate = metrics["false_negative_rate"]
        process_checks = {
            "precision": (
                precision["point"] is not None
                and precision["point"] >= 0.70
                and precision["lower"] >= 0.60
            ),
            "recall": (
                recall["point"] is not None
                and recall["point"] >= 0.85
                and recall["lower"] >= 0.75
            ),
            "false_positive_rate": (
                false_positive_rate["point"] is not None
                and false_positive_rate["point"] <= 0.15
                and false_positive_rate["upper"] <= 0.25
            ),
            "false_negative_rate": (
                false_negative_rate["point"] is not None
                and false_negative_rate["point"] <= 0.15
                and false_negative_rate["upper"] <= 0.25
            ),
        }
        checks[process] = process_checks
        passed = passed and all(process_checks.values())
    coverage = candidate_metrics["coverage"]["overall"]  # type: ignore[index]
    coverage_check = (
        coverage["point"] is not None
        and coverage["point"] >= 0.85
        and coverage["lower"] >= 0.80
    )
    checks["coverage"] = coverage_check
    passed = passed and coverage_check
    return passed, checks


def _ranking_key(candidate_metrics: dict[str, object], candidate: str) -> tuple[float, ...]:
    brier = max(
        candidate_metrics["mechanism_metrics"][process]["brier"]["point"]  # type: ignore[index]
        for process in PROCESS_NAMES
    )
    log_loss = max(
        candidate_metrics["mechanism_metrics"][process]["log_loss"]["point"]  # type: ignore[index]
        for process in PROCESS_NAMES
    )
    ece = max(
        candidate_metrics["mechanism_metrics"][process]["ece"]["point"]  # type: ignore[index]
        for process in PROCESS_NAMES
    )
    return (float(brier), float(log_loss), float(ece), COMPLEXITY_ORDER[candidate])


def select_prior(
    aggregates: dict[str, dict[str, object]],
) -> dict[str, object]:
    checks: dict[str, object] = {}
    eligible: list[tuple[tuple[float, ...], str]] = []
    for candidate in ELIGIBLE_CANDIDATE_IDS:
        passed, candidate_checks = _threshold_checks(aggregates[candidate])
        checks[candidate] = {"eligible": passed, "checks": candidate_checks}
        if passed:
            eligible.append((_ranking_key(aggregates[candidate], candidate), candidate))
    if not eligible:
        return {
            "status": "none_eligible",
            "selected_candidate": None,
            "checks": checks,
            "ranking": [],
        }
    eligible.sort()
    selected = eligible[0][1]
    grid = combined_parameter_grid()
    prior = combined_candidate_prior(selected, grid=grid)
    prior_payload = {
        "candidate_id": selected,
        "grid": [asdict(parameterization) for parameterization in grid],
        "weights": [prior[parameterization] for parameterization in grid],
    }
    return {
        "status": "selected",
        "selected_candidate": selected,
        "prior": prior_payload,
        "prior_sha256": _sha256_text(_canonical_json(prior_payload)),
        "checks": checks,
        "ranking": [
            {"candidate": candidate, "key": list(key)}
            for key, candidate in eligible
        ],
    }


def _prior_from_selection(
    selection: dict[str, object],
) -> tuple[str, dict[CombinedParameterization, float]]:
    candidate = selection.get("selected_candidate")
    prior_payload = selection.get("prior")
    if not isinstance(candidate, str) or not isinstance(prior_payload, dict):
        raise RuntimeError("no selected prior is available")
    if _sha256_text(_canonical_json(prior_payload)) != selection.get("prior_sha256"):
        raise RuntimeError("selected prior hash does not match its payload")
    grid = combined_parameter_grid()
    prior_grid = cast(list[object], prior_payload["grid"])
    prior_weights = cast(list[float], prior_payload["weights"])
    if len(prior_grid) != len(grid) or len(prior_weights) != len(grid):
        raise RuntimeError("selected prior grid does not match the inference grid")
    prior = {
        parameterization: float(weight)
        for parameterization, weight in zip(grid, prior_weights, strict=True)
    }
    return candidate, prior


def _update_lock(**changes: object) -> dict[str, object]:
    lock = _load_json(LOCK_PATH)
    lock.update(changes)
    _write_json(LOCK_PATH, lock)
    return lock


def calibration() -> dict[str, object]:
    _load_locked_manifest()
    lock = _load_json(LOCK_PATH)
    if lock.get("status") != "prepared":
        raise RuntimeError("calibration has already been run; protocol lock is not prepared")
    records = run_split("calibration", CANDIDATE_IDS)
    aggregates = {
        candidate: _aggregate_candidate(records, candidate)
        for candidate in CANDIDATE_IDS
    }
    selection = select_prior(aggregates)
    calibration_payload = {
        "protocol": PROTOCOL_ID,
        "model_version": MODEL_VERSION,
        "provenance": PROVENANCE,
        "split": "calibration",
        "candidate_ids": list(CANDIDATE_IDS),
        "scenario_manifest_sha256": lock["scenario_manifest_sha256"],
        "aggregates": aggregates,
        "replicates": records,
    }
    _write_json(CALIBRATION_RESULTS_PATH, calibration_payload)
    _write_json(SELECTION_PATH, selection)
    status = (
        "calibrated"
        if selection["status"] == "selected"
        else "calibrated_no_candidate"
    )
    _update_lock(
        status=status,
        calibrated_at=datetime.now(UTC).isoformat(),
        calibration_results_sha256=_sha256_file(CALIBRATION_RESULTS_PATH),
        selection_sha256=_sha256_file(SELECTION_PATH),
    )
    return {
        "status": selection["status"],
        "selected_candidate": selection["selected_candidate"],
        "calibration_results": str(CALIBRATION_RESULTS_PATH),
        "selection": str(SELECTION_PATH),
        "replicates": len(records),
    }


def heldout() -> dict[str, object]:
    _load_locked_manifest()
    lock = _load_json(LOCK_PATH)
    if lock.get("status") != "calibrated":
        raise RuntimeError("held-out validation requires a frozen calibration selection")
    selection = _load_json(SELECTION_PATH)
    candidate, _prior = _prior_from_selection(selection)
    records = run_split("heldout", (candidate,))
    aggregates = {candidate: _aggregate_candidate(records, candidate)}
    passed, checks = _threshold_checks(aggregates[candidate])
    heldout_payload = {
        "protocol": PROTOCOL_ID,
        "model_version": MODEL_VERSION,
        "provenance": PROVENANCE,
        "split": "heldout",
        "selected_candidate": candidate,
        "selected_prior_sha256": selection["prior_sha256"],
        "scenario_manifest_sha256": lock["scenario_manifest_sha256"],
        "passed": passed,
        "checks": checks,
        "aggregates": aggregates,
        "replicates": records,
    }
    _write_json(HELDOUT_RESULTS_PATH, heldout_payload)
    _update_lock(
        status="validated" if passed else "heldout_failed",
        heldout_completed_at=datetime.now(UTC).isoformat(),
        heldout_results_sha256=_sha256_file(HELDOUT_RESULTS_PATH),
        adopted_prior=(
            selection["prior"] if passed else None
        ),
        adopted_prior_sha256=(
            selection["prior_sha256"] if passed else None
        ),
    )
    return {
        "selected_candidate": candidate,
        "passed": passed,
        "heldout_results": str(HELDOUT_RESULTS_PATH),
        "replicates": len(records),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("prepare", "calibration", "heldout", "all"),
        required=True,
        help="lifecycle stage to run",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow prepare to overwrite a still-prepared lock",
    )
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        result = prepare(force=args.force)
    elif args.stage == "calibration":
        result = calibration()
    elif args.stage == "heldout":
        result = heldout()
    else:
        prepare(force=args.force)
        calibration_result = calibration()
        result = {
            "prepare": "complete",
            "calibration": calibration_result,
        }
        if calibration_result["status"] == "selected":
            result["heldout"] = heldout()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
