"""Pure tool implementations exposed over MCP.

These functions contain no SDK dependency so they can be tested directly; the server
module only wraps them.
"""

from __future__ import annotations

from evoprobe.api.serializers import (
    analysis_response,
    combined_response,
    dataset_detail,
    dataset_summary,
    sampling_response,
)
from evoprobe.data import DatasetStore
from evoprobe.inference.analysis import analyze_dataset, analyze_dataset_combined
from evoprobe.models import ParameterScale
from evoprobe.sampling import recommend_sampling


def list_datasets() -> list[dict[str, object]]:
    """List curated datasets with provenance and shape metadata."""
    return [
        dataset_summary(record).model_dump(mode="json")
        for record in DatasetStore().list().datasets
    ]


def get_dataset(dataset_id: str) -> dict[str, object]:
    """Return one dataset's metadata, baselines, and observations."""
    return dataset_detail(DatasetStore().get(dataset_id)).model_dump(mode="json")


def analyze_dataset_families(
    dataset_id: str,
    scale: str = "raw",
    allele_copy_count: int | None = None,
) -> dict[str, object]:
    """Compare drift, selection, mutation and migration with diagnostics."""
    record = DatasetStore().get(dataset_id)
    analysis = analyze_dataset(
        record,
        scale=ParameterScale(scale),
        allele_copy_count=allele_copy_count,
    )
    return analysis_response(analysis).model_dump(mode="json")


def recommend_next_sampling(
    dataset_id: str, sample_size: int | None = None
) -> dict[str, object]:
    """Recommend the candidate generation with maximum expected information gain."""
    record = DatasetStore().get(dataset_id)
    analysis = analyze_dataset(record)
    result = recommend_sampling(record, analysis.comparison, sample_size=sample_size)
    return sampling_response(record, result).model_dump(mode="json")


def analyze_combined_mechanisms(
    dataset_id: str, allele_copy_count: int | None = None
) -> dict[str, object]:
    """Posterior over combined mutation/migration/selection parameterizations."""
    record = DatasetStore().get(dataset_id)
    analysis = analyze_dataset_combined(record, allele_copy_count=allele_copy_count)
    return combined_response(analysis).model_dump(mode="json")
