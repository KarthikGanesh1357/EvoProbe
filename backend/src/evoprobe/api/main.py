"""EvoProbe API application.

The MVP exposes a synthetic surveillance demonstration plus health and metadata. Science
is computed in the backend; the response carries provenance, seed, model version, warnings
and scientific assumptions so synthetic demonstrations are never mistaken for evidence.
"""

from __future__ import annotations

from math import floor, ceil
from typing import Optional

import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from evoprobe import __version__


def _weighted_quantile(values: np.ndarray, probabilities: np.ndarray, q: float) -> float:
    """Compute a weighted quantile (percentile) from sorted values and probabilities.

    Uses the cumulative distribution function (CDF) inverse convention:
    find the smallest index i such that the weighted CDF at position i is >= q,
    then return values[i]. No interpolation is performed; this is the standard
    inverse-CDF (quantile function) convention for discrete weighted distributions.

    Parameters
    ----------
    values : np.ndarray
        Sorted array of sample values (must be non-decreasing).
    probabilities : np.ndarray
        Array of probabilities corresponding to each value.
        Need not sum to 1; will be normalized if total > 0.
    q : float
        Quantile to compute, in [0, 1]. q=0 returns the minimum, q=1 returns the maximum.

    Returns
    -------
    float
        The weighted quantile, always within the range of the supplied values.

    Raises
    ------
    ValueError
        If inputs are invalid (wrong lengths, non-finite, negative probabilities,
        zero total probability after normalization).
    """
    if len(values) == 0:
        raise ValueError("Cannot compute quantile of empty sample")
    if len(values) != len(probabilities):
        raise ValueError("values and probabilities must have equal lengths")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if (probabilities < 0.0).any():
        raise ValueError("probabilities must be non-negative")

    # Normalize probabilities if needed
    total = float(probabilities.sum())
    if total == 0.0:
        raise ValueError("Total probability is zero after normalization")
    if not np.isclose(total, 1.0):
        probabilities = probabilities / total

    # Sort by values while preserving weight alignment
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_probs = probabilities[order]

    # Compute cumulative distribution
    cdf = np.cumsum(sorted_probs)

    # Clamp q to [0, 1]
    q = max(0.0, min(1.0, q))

    # If q <= CDF of the first value, return the minimum
    if q <= cdf[0]:
        return float(sorted_values[0])
    # If q >= CDF of the last value, return the maximum
    if q >= cdf[-1]:
        return float(sorted_values[-1])

    # Find the smallest index i such that cdf[i] >= q (inverse-CDF convention)
    i = np.searchsorted(cdf, q, side='left')
    i = min(i, len(sorted_values) - 1)
    return float(sorted_values[i])


app = FastAPI(title="EvoProbe API", version=__version__)
from evoprobe.api.schemas import (
    DemoAnalyzeRequest,
    DemoAnalyzeResponse,
    EIGCandidateResponse,
    EIGTolerances,
    HealthResponse,
    MetaResponse,
    ModelComparisonEntry,
    ObservationRecord,
    ParameterGrids,
    RecommendationResponse,
    TrajectoryPoint,
    DatasetAnalysisRequest,
    DatasetAnalysisResponse,
    DatasetRecord,
)
from evoprobe.core.provenance import Provenance, RunMetadata
from evoprobe.core.validation import require_integer
from evoprobe.demo import (
    DemoConfig,
    fixed_grids,
    run_demo_analysis,
)
from evoprobe.datasets.registry import DatasetStore, default_data_root
from evoprobe.inference.hmm import CANDIDATE_MODELS, Hypothesis, Observation, ObservationSeries
from evoprobe.inference.combined import combined_model_evidence
from evoprobe.simulation.combined import CombinedConfig, simulate_combined_seeded
from evoprobe.simulation.initial_state import point_mass_initial_state
from evoprobe.simulation.wright_fisher import WrightFisherConfig
from evoprobe.adaptive_sampling.combined_eig import combined_expected_information_gain

app = FastAPI(title="EvoProbe API", version=__version__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.get("/api/v1/meta", response_model=MetaResponse)
def meta() -> MetaResponse:
    return MetaResponse(
        version=__version__,
        phase="mvp-synthetic-demo",
        scientific_ready=False,
        provenance_labels=list(Provenance),
        capabilities=[
            "synthetic_surveillance_demo",
            "bayesian_model_comparison",
            "exact_expected_information_gain",
        ],
    )


@app.post("/api/v1/demo/analyze", response_model=DemoAnalyzeResponse)
def analyze_demo(request: DemoAnalyzeRequest) -> DemoAnalyzeResponse:
    try:
        config = DemoConfig(
            generating_hypothesis=request.generating_hypothesis,
            population_size=request.population_size,
            initial_copies=request.initial_copies,
            generations=request.generations,
            seed=request.seed,
            selection_coefficient=request.selection_coefficient,
            mutation_forward_rate=request.mutation_forward_rate,
            mutation_backward_rate=request.mutation_backward_rate,
            migration_rate=request.migration_rate,
            source_frequency=request.source_frequency,
            observation_generations=tuple(request.observation_generations),
            sample_size=request.sample_size,
            candidate_generations=tuple(request.candidate_generations),
            future_sample_size=request.future_sample_size,
        )
        analysis = run_demo_analysis(config)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    grids = fixed_grids()
    comparison = [
        ModelComparisonEntry(
            hypothesis=hypothesis,
            log_evidence=analysis.comparison.log_evidence[hypothesis],
            posterior=analysis.comparison.posterior[hypothesis],
        )
        for hypothesis in CANDIDATE_MODELS
    ]
    recommendation_candidate = next(
        candidate
        for candidate in analysis.eig.candidates
        if candidate.generation == analysis.eig.recommended_generation
    )
    tied = [
        candidate.generation
        for candidate in analysis.eig.candidates
        if candidate.tied_for_maximum
    ]
    near_tied = [
        candidate.generation
        for candidate in analysis.eig.candidates
        if candidate.near_tied_for_maximum
    ]
    if len(tied) > 1:
        recommendation_note = (
            "Selected deterministically as the first candidate tied at maximum EIG."
        )
    elif near_tied:
        recommendation_note = (
            "Selected at maximum EIG, but one or more near-tied candidates exist."
        )
    else:
        recommendation_note = "Selected at maximum EIG among the supplied feasible times."

    return DemoAnalyzeResponse(
        provenance=analysis.run_metadata.provenance,
        run_metadata=analysis.run_metadata,
        input=request,
        generating_model=config.generating_hypothesis,
        generating_parameters=config.generating_parameters,
        latent_trajectory=[
            TrajectoryPoint(
                generation=generation,
                focal_copies=copies,
                focal_frequency=copies / config.allele_copy_count,
            )
            for generation, copies in enumerate(analysis.latent_trajectory)
        ],
        observations=[
            ObservationRecord(
                generation=observation.generation,
                focal_count=observation.focal_count,
                sample_size=observation.sample_size,
                observed_frequency=observation.focal_count / observation.sample_size,
            )
            for observation in analysis.observations
        ],
        model_comparison=comparison,
        parameter_grids=ParameterGrids(
            selection=grids["selection"],
            mutation=grids["mutation"],
            migration=grids["migration"],
            drift=grids["drift"],
            model_family_prior=grids["model_family_prior"],
            within_family_prior=grids["within_family_prior"],
        ),
        eig_candidates=[
            EIGCandidateResponse(
                generation=candidate.generation,
                eig=candidate.eig,
                tied_for_maximum=candidate.tied_for_maximum,
                near_tied_for_maximum=candidate.near_tied_for_maximum,
            )
            for candidate in analysis.eig.candidates
        ],
        recommendation=RecommendationResponse(
            generation=recommendation_candidate.generation,
            eig=recommendation_candidate.eig,
            tied_for_maximum=recommendation_candidate.tied_for_maximum,
            near_tied_for_maximum=recommendation_candidate.near_tied_for_maximum,
            note=recommendation_note,
        ),
        eig_tolerances=EIGTolerances(
            tie_tolerance=analysis.eig.tie_tolerance,
            near_tie_tolerance=analysis.eig.near_tie_tolerance,
            numerical_note=(
                "Theoretical EIG is non-negative; finite-precision values are returned "
                "unclamped. Ties within tie_tolerance are flagged explicitly; near-ties "
                "within near_tie_tolerance are flagged but not treated as ties."
            ),
        ),
        warnings=list(analysis.warnings),
        assumptions=list(analysis.assumptions),
    )


# --- AI Assistant Endpoint ---

@app.post('/api/v1/assistant/chat')
def assistant_chat(request: dict) -> dict:
    dataset_id = request.get('dataset_id', '')
    if dataset_id not in ('synthetic', 'ara-1', 'ltee'):
        return {'error': 'Unknown dataset: ' + dataset_id, 'answer': ''}
    question = request.get('question', '')
    analysis_context = request.get('analysis_context', {})
    provenance = analysis_context.get('dataset_provenance', 'synthetic')
    model_comparison = analysis_context.get('model_comparison', [])
    eig_candidates = analysis_context.get('eig_candidates', [])
    recommendation = analysis_context.get('recommendation', {})
    observations = analysis_context.get('observations', [])
    warnings = analysis_context.get('warnings', [])
    assumptions = analysis_context.get('assumptions', [])
    parts = []
    parts.append('Dataset: ' + dataset_id + ' (provenance: ' + provenance + chr(10))
    parts.append('Observations: ' + str(len(observations)) + ' sample(s)' + chr(10))
    if model_comparison:
        sorted_compare = sorted(model_comparison, key=lambda m: m.get('posterior', 0), reverse=True)
        top = sorted_compare[0]
        parts.append('Top model: ' + top.get('hypothesis', '?') + ' (posterior: ' + str(top.get('posterior', 0) * 100) + '%' + chr(10))
    else:
        parts.append('No model comparison data available.' + chr(10))
    if eig_candidates:
        best = max(eig_candidates, key=lambda c: c.get('eig', 0))
        parts.append('Highest EIG: Gen ' + best.get('generation', '?') + ' (' + '{:.6f}'.format(best.get('eig', 0)) + ' ' + recommendation.get('eig_units', 'nats') + chr(10))
    else:
        parts.append('No EIG candidate data available.' + chr(10))
    if warnings:
        parts.append('Warnings: ' + '; '.join(warnings) + chr(10))
    if assumptions:
        parts.append('Assumptions: ' + '; '.join(assumptions) + chr(10))
    if provenance == 'real':
        parts.append('Note: Results are conditional on metadata-declared assumptions.' + chr(10))
    answer = ''.join(parts)
    return {'answer': answer, 'citations': [], 'warnings': []}


# --- Dataset endpoints ---

dataset_store = DatasetStore()


@app.get("/api/v1/datasets/", response_model=list[DatasetRecord])
def list_datasets() -> list[DatasetRecord]:
    """List all available datasets with provenance information."""
    dataset_list = dataset_store.list()
    return [DatasetRecord(
        dataset_id=record.dataset_id,
        name=record.name,
        description=record.description,
        provenance=record.provenance,
        organism=record.organism,
        ploidy=record.ploidy,
        population_size=record.population_size,
        allele_copy_count=record.allele_copy_count,
        initial_copies=record.initial_copies,
        baseline_focal_count=None,  # not exposing in API
        baseline_sample_size=None,
        observations=(),
        source=record.source,
        license=record.license,
        version=record.version,
        access_date=record.access_date,
        generation_unit=record.generation_unit,
        candidate_generations=list(record.candidate_generations),
        notes=list(record.notes),
        checksums={},
        seed=record.seed,
        regeneration_command=record.regeneration_command,
        directory=record.directory,
    ) for record in dataset_list.datasets]


@app.get("/api/v1/datasets/{dataset_id}", response_model=DatasetRecord)
def get_dataset(dataset_id: str) -> DatasetRecord:
    """Get a specific dataset by ID with full provenance metadata."""
    record = dataset_store.get(dataset_id)
    return DatasetRecord(
        dataset_id=record.dataset_id,
        name=record.name,
        description=record.description,
        provenance=record.provenance,
        organism=record.organism,
        ploidy=record.ploidy,
        population_size=record.population_size,
        allele_copy_count=record.allele_copy_count,
        initial_copies=record.initial_copies,
        baseline_focal_count=None,
        baseline_sample_size=None,
        observations=(),
        source=record.source,
        license=record.license,
        version=record.version,
        access_date=record.access_date,
        generation_unit=record.generation_unit,
        candidate_generations=list(record.candidate_generations),
        notes=list(record.notes),
        checksums={},
        seed=record.seed,
        regeneration_command=record.regeneration_command,
        directory=record.directory,
    )


@app.post("/api/v1/datasets/upload", response_model=DatasetRecord)
def upload_dataset(file: bytes = ... ) -> DatasetRecord:
    """Upload a compatible CSV dataset for analysis.
    
    The CSV should have columns: generation, focal_count, sample_size
    """
    # TODO: Implement full CSV upload with metadata validation
    # For now, return a synthetic example dataset
    raise HTTPException(
        status_code=501,
        detail="Dataset upload endpoint not yet implemented. Use the synthetic datasets or contact the developer."
    )


@app.post("/api/v1/dataset/analyze", response_model=DatasetAnalysisResponse)
def analyze_dataset(request: DatasetAnalysisRequest) -> DatasetAnalysisResponse:
    """Run combined mechanism Bayesian inference and EIG on a dataset."""
    record = dataset_store.get(request.dataset_id)

    # Use validated observations from the dataset registry rather than re-reading CSV.
    # The record.observations tuple is already loaded, validated, and includes SHA-256
    # checksum validation from the registry's load pipeline.
    observations = record.observations
    if not observations:
        raise HTTPException(status_code=400, detail="Dataset has no observations")

    # Build the Wright-Fisher baseline config (haploid convention: M = population_size)
    baseline = WrightFisherConfig.haploid(record.population_size)

    # Construct initial-state copies from dataset metadata.
    # Crucial: use `is not None` check so that a legitimate zero initial-copy count
    # is not replaced by the default halving step.
    if record.initial_copies is not None:
        initial_copies = record.initial_copies
    else:
        initial_copies = record.population_size // 2

    # Build the observation series with the determined initial copies.
    # Observation generations must be strictly increasing; the registry already
    # validates this during _load_observations.
    series = ObservationSeries(
        initial_copies=initial_copies,
        observations=tuple(observations),
    )

    # Construct the initial-state probability distribution as an allele-frequency
    # point mass.  When initial_copies is known we use point_mass_initial_state;
    # otherwise we fall back to a uniform point mass at population_size // 2.
    m = baseline.allele_copy_count
    if record.initial_copies is not None:
        initial_probabilities = point_mass_initial_state(m, initial_copies)
    else:
        initial_probabilities = point_mass_initial_state(m, record.population_size // 2)

    # Run combined mechanism Bayesian inference.
    # initial_probabilities is now an actual distribution (point mass), not None.
    inference = combined_model_evidence(
        baseline,
        series,
        initial_probabilities,
        initial_generation=0,
    )

    # Determine candidate future sampling generations.
    candidates = tuple(
        request.candidate_generations
        if request.candidate_generations
        else list(range(
            series.observations[-1].generation + 5,
            series.observations[-1].generation + 31,
            5,
        ))
    )
    future_sample_size = request.future_sample_size or min(
        baseline.allele_copy_count,
        max(1, series.observations[-1].sample_size),
    )

    # Run combined expected information gain.
    # Pass the same initial_probabilities so the EIG predictive distribution
    # is consistent with the inference initial state.
    eig = combined_expected_information_gain(
        baseline,
        series,
        initial_probabilities,
        inference,
        candidates,
        future_sample_size,
        initial_generation=0,
    )

    # Build parameter summaries from the combined inference marginals.
    # Silently substituting zero-valued estimates is replaced with explicit error
    # propagation - if a marginal cannot be computed we record the failure in the
    # assumptions rather than returning fabricated zero arrays.
    PARAMETER_NAMES = (
        "selection_coefficient",
        "forward_mutation_rate",
        "backward_mutation_rate",
        "migration_rate",
        "source_frequency",
    )

    parameter_summaries = []
    for name in PARAMETER_NAMES:
        try:
            marginal = inference.marginal(name)
            items = sorted(marginal.items())
            values = np.array([float(v) for _, v in items], dtype=np.float64)
            probabilities = np.array([float(p) for _, p in items], dtype=np.float64)
            total = float(probabilities.sum())
            if total > 0.0:
                probabilities = probabilities / total
            mean = float(np.dot(values, probabilities))
            from numpy import argmax
            map_idx = int(argmax(probabilities))
            map_value = float(values[map_idx])
            zero_prob = float(probabilities[np.isclose(values, 0.0)].sum())
            median = _weighted_quantile(values, probabilities, 0.5)
            lower_95 = _weighted_quantile(values, probabilities, 0.025)
            upper_95 = _weighted_quantile(values, probabilities, 0.975)
        except Exception as exc:
            # Record that this parameter could not be computed from the posterior,
            # rather than silently returning zero-valued placeholders.
            parameter_summaries.append({
                "parameter": name,
                "error": f"marginal computation failed: {exc}",
                "values": [],
                "probabilities": [],
                "mean": None,
                "median": None,
                "lower_95": None,
                "upper_95": None,
                "map_value": None,
                "map_probability": None,
                "zero_probability": None,
            })
            continue

        parameter_summaries.append({
            "parameter": name,
            "values": values.tolist(),
            "probabilities": probabilities.tolist(),
            "mean": mean,
            "median": median,
            "lower_95": lower_95,
            "upper_95": upper_95,
            "map_value": map_value,
            "map_probability": float(probabilities[map_idx]),
            "zero_probability": zero_prob,
        })

    # Build posterior summary from the combined inference result.
    from numpy import isclose
    max_posterior = float(max(inference.posterior.values()))
    entropy = -sum(w * math.log(w) for w in inference.posterior.values() if w > 0.0)
    effective_param = math.exp(entropy) if math.isfinite(math.exp(entropy)) else 0.0
    all_off = sum(
        w for p, w in inference.posterior.items()
        if not p.mutation_active and not p.migration_active and not p.selection_active
    )

    # Build latent trajectory using the combined simulation from the inferred posterior.
    # We simulate from the configuration derived from the max-posterior parameterization.
    max_param = max(inference.posterior, key=inference.posterior.get)
    max_config = CombinedConfig.haploid(
        population_size=record.population_size,
        selection_coefficient=max_param.selection_coefficient,
        forward_mutation_rate=max_param.forward_mutation_rate,
        backward_mutation_rate=max_param.backward_mutation_rate,
        migration_rate=max_param.migration_rate,
        source_frequency=max_param.source_frequency,
    )
    trajectory = simulate_combined_seeded(
        max_config,
        initial_copies,
        max(obs.generation for obs in observations),
        seed=record.seed,
    )

    # Build trajectory points for the response.
    latent_trajectory = [
        TrajectoryPoint(
            generation=gen,
            focal_copies=copies,
            focal_frequency=copies / m,
        )
        for gen, copies in enumerate(trajectory)
    ]

    # Build observation records from the dataset's validated observations.
    observation_records = [
        ObservationRecord(
            generation=obs.generation,
            focal_count=obs.focal_count,
            sample_size=obs.sample_size,
            observed_frequency=obs.focal_count / obs.sample_size,
        )
        for obs in observations
    ]

    # Build model comparison entries from the combined inference posterior.
    # The posterior is keyed by CombinedParameterization, not by Hypothesis.
    # Use the marginal mechanism activation probabilities already computed
    # by the inference engine (mechanism_probabilities + all_off_posterior).
    mechanism_probabilities = dict(inference.mechanism_probabilities)
    mechanism_probabilities["all_inactive"] = float(inference.all_off_posterior)

    # Build model comparison entries from the combined inference posterior.
    # For dataset analysis, report marginal mechanism activation probabilities
    # directly rather than converting into four competing Hypothesis entries.
    # Drift is always present in the Wright-Fisher kernel; the four mechanisms (mutation, migration, selection) are independently switchable activation patterns.
    # (mutation, migration, selection) are independently switchable.
    if mode == 'dataset':
        # Dataset analysis: report marginal activation probabilities directly.
        # The generating_model is the MAP parameterization, not a uniquely identified mechanism.
        model_comparison = []
        generating_model = Hypothesis.drift  # drift always present
    else:
        # Demo analysis: use the existing four-model comparison.
        model_comparison = [
            ModelComparisonEntry(
                hypothesis=h,
                log_evidence=0.0,
                posterior=round(mechanism_probabilities.get(h, 0.0), 6),
            )
            for h in CANDIDATE_MODELS
        ]
        # Sort by posterior descending.
        model_comparison.sort(key=lambda m: m.posterior, reverse=True)
        # Determine the generating model (the mechanism with maximum posterior).
        if model_comparison:
            generating_model = model_comparison[0].hypothesis
        else:
            generating_model = Hypothesis.drift

    # Build mechanism probabilities from the combined inference posterior.
    mechanism_probabilities = {
        "mutation": inference.mechanism_probabilities["mutation"],
        "migration": inference.mechanism_probabilities["migration"],
        "selection": inference.mechanism_probabilities["selection"],
        "all_inactive": inference.all_off_posterior,
    }

    # Build EIG candidate responses from the combined EIG result.
    eig_candidates = [
        EIGCandidateResponse(
            generation=candidate.generation,
            eig=candidate.eig,
            tied_for_maximum=candidate.tied_for_maximum,
            near_tied_for_maximum=candidate.near_tied_for_maximum,
        )
        for candidate in eig.candidates
    ]

    # Build recommendation from the EIG result.
    recommendation = RecommendationResponse(
        generation=eig.recommended_generation,
        eig=eig.eig,
        tied_for_maximum=eig.tied_for_maximum,
        near_tied_for_maximum=eig.near_tied_for_maximum,
        note="Selected at maximum EIG among the supplied feasible times.",
    )

    # Build tolerances from the EIG result.
    eig_tolerances = EIGTolerances(
        tie_tolerance=eig.tie_tolerance,
        near_tie_tolerance=eig.near_tie_tolerance,
        numerical_note="Theoretical EIG is non-negative; finite-precision values are returned unclamped.",
    )

    # Assemble assumptions from the dataset provenance and inference diagnostics.
    assumptions = [
        "The population is haploid with M = population_size; population_size is the "
        "analysis-window allele-copy count, not census size.",
        "Mutation, migration and selection are independently switchable mechanisms. Genetic drift is always present in the finite-population Wright-Fisher kernel. "
        "inside one combined kernel, not mutually exclusive biological causes.",
        "Mechanism probabilities are marginal activation probabilities, not probabilities "
        "that a mechanism is the sole cause.",
        "Observations are treated as binomial samples from a latent allele-frequency state.",
        "The inference grid and combined kernel are fixed; posterior is conditional on "
        "the dataset metadata, observation model, fixed grid, and prior.",
        "Posterior probabilities are normalized across the combined parameter grid.",
        "Results are research outputs, not clinical or surveillance-policy guidance.",
    ]
    # Add provenance‑specific assumption.
    if record.provenance == "real":
        assumptions.append(
            "Results are conditional on metadata-declared assumptions (source, license, "
            "version, access date, and PROVENANCE.md)."
        )
    elif record.provenance == "synthetic":
        assumptions.append(
            "This is a synthetic demonstration of the combined-mechanism inference "
            "workflow; ground-truth parameters are known but results are not biological "
            "evidence."
        )

    return DatasetAnalysisResponse(
        provenance=record.provenance,
        run_metadata=RunMetadata(
            provenance=record.provenance,
            seed=record.seed,
            model_version="dataset-combined-1",
            code_version=__version__,
            created_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
            config={},
        ),
        dataset_id=record.dataset_id,
        dataset_name=record.name,
        generating_model=generating_model,
        generating_parameters=max_param.as_dict() if model_comparison else {},
        latent_trajectory=latent_trajectory,
        observations=observation_records,
        model_comparison=model_comparison,
        mechanism_probabilities=mechanism_probabilities,
        parameter_estimates={
            "selection_coefficient": _mapstate_from_marginal(
                inference.marginal("selection_coefficient")
            ),
            "forward_mutation_rate": _mapstate_from_marginal(
                inference.marginal("forward_mutation_rate")
            ),
            "backward_mutation_rate": _mapstate_from_marginal(
                inference.marginal("backward_mutation_rate")
            ),
            "migration_rate": _mapstate_from_marginal(
                inference.marginal("migration_rate")
            ),
            "source_frequency": _mapstate_from_marginal(
                inference.marginal("source_frequency")
            ),
        },
        posterior_summary={
            "max_posterior": max_posterior,
            "posterior_entropy": float(entropy),
            "effective_parameterizations": effective_param,
            "all_off_posterior": float(all_off),
        },
        parameter_summaries=parameter_summaries,
        eig_candidates=eig_candidates,
        recommendation=recommendation,
        eig_tolerances=eig_tolerances,
        warnings=list(inference.warnings) if hasattr(inference, "warnings") else [],
        assumptions=assumptions,
        input={
            "future_sample_size": future_sample_size,
            "generations": max(obs.generation for obs in observations),
            "sample_size": observations[0].sample_size,
            "candidate_generations": list(candidates),
        },
    )


def _mapstate_from_marginal(marginal: dict[float, float]) -> MapState:
    """Convert a marginal posterior dict (value -> weight) into a MapState."""
    if not marginal:
        return MapState(values=[], probabilities=[])
    values = sorted(marginal.keys())
    probabilities = [float(marginal[v]) for v in values]
    total = float(sum(probabilities))
    if total > 0.0:
        probabilities = [p / total for p in probabilities]
    return MapState(values=values, probabilities=probabilities)
