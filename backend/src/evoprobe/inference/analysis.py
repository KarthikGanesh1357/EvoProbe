"""End-to-end inference for one curated dataset: comparison plus diagnostics.

This is the seam between the data layer (:mod:`evoprobe.data`) and the scientific
inference core. It never reads ground truth, even when the dataset is synthetic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from evoprobe import __version__
from evoprobe.core.provenance import Provenance
from evoprobe.core.validation import require_integer
from evoprobe.data import DatasetMetadata, DatasetRecord
from evoprobe.inference.combined_mechanisms import (
    CombinedModelResult,
    compare_combined_models,
)
from evoprobe.inference.comparison import ModelComparisonResult, compare_models
from evoprobe.inference.diagnostics import IdentifiabilityDiagnostics, diagnose
from evoprobe.inference.hierarchical import compare_models_hierarchical, split_groups
from evoprobe.models import (
    CombinedParameters,
    Hypothesis,
    ParameterGrid,
    ParameterScale,
    resolve_grids,
)

MODEL_VERSION = "2.0.0"

_REAL_DATA_CAVEAT = (
    "real data: results are conditional on the metadata-declared population size, "
    "baseline, and sampling model; they are not biological validation"
)

# LTEE populations are closed by experimental design, so migration is impossible and
# gets zero prior mass. The remaining standalone families share the mass equally. This
# is a design fact declared before analysis, never a data-driven choice.
LTEE_FAMILY_PRIOR: dict[Hypothesis, float] = {
    Hypothesis.drift: 1.0 / 3.0,
    Hypothesis.selection: 1.0 / 3.0,
    Hypothesis.mutation: 1.0 / 3.0,
    Hypothesis.migration: 0.0,
}


@dataclass(frozen=True, slots=True)
class DatasetAnalysis:
    """Inference result for one dataset, with the provenance needed to interpret it."""

    dataset_id: str
    provenance: Provenance
    organism: str
    ploidy: str
    population_size: int
    allele_copy_count: int
    initial_copies: int
    initial_generation: int
    parameter_scale: str
    groups: int
    comparison: ModelComparisonResult
    diagnostics: IdentifiabilityDiagnostics
    warnings: tuple[str, ...]
    model_version: str
    code_version: str
    seed: int | None


@dataclass(frozen=True, slots=True)
class CombinedDatasetAnalysis:
    """Combined-mechanism posterior for one dataset."""

    dataset_id: str
    provenance: Provenance
    organism: str
    ploidy: str
    population_size: int
    allele_copy_count: int
    initial_copies: int
    initial_generation: int
    groups: int
    combined: CombinedModelResult
    warnings: tuple[str, ...]
    model_version: str
    code_version: str
    seed: int | None


def _resolve_inputs(
    record: DatasetRecord, allele_copy_count: int | None
) -> tuple[int, int, int]:
    metadata = record.metadata
    if metadata.ploidy != "haploid":
        raise ValueError("the current inference MVP supports haploid datasets only")
    if metadata.initial_copies is None:
        raise ValueError("dataset metadata must declare initial_copies")
    m = (
        metadata.allele_copy_count
        if allele_copy_count is None
        else require_integer(allele_copy_count, "allele_copy_count")
    )
    if m <= 0:
        raise ValueError("allele_copy_count must be positive")
    if metadata.initial_copies > m:
        raise ValueError("initial_copies must not exceed the allele-copy count")
    initial_generation = metadata.baseline.generation if metadata.baseline else 0
    return m, metadata.initial_copies, initial_generation


def _group_initial_states(
    metadata: DatasetMetadata, m: int
) -> dict[str, tuple[int, int]]:
    """Scale each group's observed baseline frequency to ``M`` allele copies."""
    return {
        group: (
            min(m, round(baseline.focal_count / baseline.sample_size * m)),
            baseline.generation,
        )
        for group, baseline in metadata.group_baselines.items()
    }


def analyze_dataset(
    record: DatasetRecord,
    *,
    family_prior: Mapping[Hypothesis, float] | None = None,
    grids: Mapping[Hypothesis, ParameterGrid] | None = None,
    scale: ParameterScale = ParameterScale.raw,
    allele_copy_count: int | None = None,
) -> DatasetAnalysis:
    """Run family comparison and diagnostics for a validated dataset record.

    ``allele_copy_count`` overrides the metadata population size as an explicit modeling
    choice; ``scale`` selects raw or diffusion-unit grids. Explicit ``grids`` take
    precedence over ``scale``.
    """
    metadata = record.metadata
    m, initial_copies, initial_generation = _resolve_inputs(record, allele_copy_count)
    active_grids = grids if grids is not None else resolve_grids(scale, m)
    groups = split_groups(
        record.observations,
        initial_copies=initial_copies,
        initial_generation=initial_generation,
        group_initial_states=_group_initial_states(metadata, m),
    )
    if len(groups) > 1:
        comparison = compare_models_hierarchical(
            m,
            groups,
            family_prior=family_prior,
            grids=active_grids,
        )
    else:
        comparison = compare_models(
            m,
            record.observations,
            initial_copies,
            initial_generation=initial_generation,
            family_prior=family_prior,
            grids=active_grids,
        )
    diagnostics = diagnose(comparison, m=m, initial_copies=initial_copies)
    warnings = list(diagnostics.warnings)
    if len(groups) > 1:
        warnings.append(
            f"hierarchical: parameters are shared across {len(groups)} replicate groups; "
            f"each group has an independent latent trajectory and its own baseline initial "
            f"state where declared"
        )
        boundary_groups = [
            group.group for group in groups if group.initial_copies in (0, m)
        ]
        if boundary_groups:
            warnings.append(
                f"hierarchical: {len(boundary_groups)} group(s) start at allele loss or "
                f"fixation ({', '.join(boundary_groups)}); mechanisms are not "
                f"identifiable within those groups"
            )
    if metadata.provenance is not Provenance.synthetic:
        warnings.append(_REAL_DATA_CAVEAT)
    return DatasetAnalysis(
        dataset_id=metadata.dataset_id,
        provenance=metadata.provenance,
        organism=metadata.organism,
        ploidy=metadata.ploidy,
        population_size=metadata.population_size,
        allele_copy_count=m,
        initial_copies=initial_copies,
        initial_generation=initial_generation,
        parameter_scale=scale.value,
        groups=len(groups),
        comparison=comparison,
        diagnostics=diagnostics,
        warnings=tuple(warnings),
        model_version=MODEL_VERSION,
        code_version=__version__,
        seed=metadata.seed,
    )


def analyze_dataset_combined(
    record: DatasetRecord,
    *,
    allele_copy_count: int | None = None,
    grid: tuple[CombinedParameters, ...] | None = None,
) -> CombinedDatasetAnalysis:
    """Run the combined-mechanism posterior for a validated dataset record."""
    metadata = record.metadata
    m, initial_copies, initial_generation = _resolve_inputs(record, allele_copy_count)
    if len({observation.group for observation in record.observations}) > 1:
        raise ValueError(
            "combined-mechanism analysis for grouped datasets is not yet implemented"
        )
    combined = compare_combined_models(
        m,
        record.observations,
        initial_copies,
        initial_generation=initial_generation,
        grid=grid,
    )
    warnings: list[str] = [
        "mechanism activation probabilities inherit the fixed combined-grid "
        "composition; they are not calibrated mechanism frequencies"
    ]
    if combined.max_posterior < 0.5:
        warnings.append(
            f"combined parameter posterior is dispersed (max {combined.max_posterior:.3f}); "
            f"activation probabilities are weakly identified"
        )
    if metadata.provenance is not Provenance.synthetic:
        warnings.append(_REAL_DATA_CAVEAT)
    return CombinedDatasetAnalysis(
        dataset_id=metadata.dataset_id,
        provenance=metadata.provenance,
        organism=metadata.organism,
        ploidy=metadata.ploidy,
        population_size=metadata.population_size,
        allele_copy_count=m,
        initial_copies=initial_copies,
        initial_generation=initial_generation,
        groups=len({observation.group for observation in record.observations}),
        combined=combined,
        warnings=tuple(warnings),
        model_version=MODEL_VERSION,
        code_version=__version__,
        seed=metadata.seed,
    )
