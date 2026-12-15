"""Canonical dataset contracts shared by real ingestion and synthetic simulation.

A dataset on disk is a directory containing ``metadata.json``, an observations CSV, and a
``PROVENANCE.md`` (required for real data). Synthetic datasets additionally carry a
``ground_truth.json`` manifest. Downstream code reads only these models, so it never has
to know whether the observations were measured or simulated.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evoprobe.core.provenance import Provenance

DATASET_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
GROUP_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
DEFAULT_GROUP = "all"
OBSERVATION_COLUMNS: tuple[str, ...] = ("generation", "focal_count", "sample_size")
GROUPED_OBSERVATION_COLUMNS: tuple[str, ...] = (*OBSERVATION_COLUMNS, "group")


def _require_simple_file_name(value: str, name: str) -> str:
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"{name} must be a plain file name inside the dataset directory")
    return value


class Observation(BaseModel):
    """Allele-copy counts sampled at one generation.

    ``focal_count`` counts sampled copies of the focal allele out of ``sample_size``
    assayed copies; it is an observation, never the true population count.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    generation: int = Field(ge=0)
    focal_count: int = Field(ge=0)
    sample_size: int = Field(gt=0)
    group: str = Field(default=DEFAULT_GROUP, min_length=1)

    @model_validator(mode="after")
    def _counts_fit_sample(self) -> Observation:
        if self.focal_count > self.sample_size:
            raise ValueError("focal_count must not exceed sample_size")
        return self


class Baseline(Observation):
    """Observed counts at the analysis-window start, treated as a known point mass."""

    generation: int = Field(default=0, ge=0)


def _validate_increasing(series: Sequence[Observation], prefix: str = "") -> None:
    for previous, current in zip(series, series[1:], strict=False):
        if current.generation <= previous.generation:
            raise ValueError(
                f"{prefix}observation generations must be strictly increasing "
                f"({previous.generation} followed by {current.generation})"
            )


def validate_observation_series(observations: tuple[Observation, ...]) -> None:
    """Require a non-empty series with strictly increasing generations per group.

    A dataset is either entirely ungrouped or entirely split into named groups; each
    group is an independent replicate and only its own generations must increase.
    """
    if not observations:
        raise ValueError("at least one observation is required")
    grouped = any(observation.group != DEFAULT_GROUP for observation in observations)
    if grouped and any(observation.group == DEFAULT_GROUP for observation in observations):
        raise ValueError(
            "observations must be either all ungrouped or all assigned to named groups"
        )
    if not grouped:
        _validate_increasing(observations)
        return
    by_group: dict[str, list[Observation]] = {}
    for observation in observations:
        by_group.setdefault(observation.group, []).append(observation)
    for group, series in by_group.items():
        _validate_increasing(tuple(series), prefix=f"group {group!r}: ")


class DatasetMetadata(BaseModel):
    """Contents of a dataset's ``metadata.json``."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: str
    description: str = ""
    provenance: Provenance
    organism: str = "Escherichia coli"
    ploidy: Literal["haploid", "diploid"] = "haploid"
    population_size: int = Field(gt=0)
    initial_copies: int | None = Field(default=None, ge=0)
    baseline: Baseline | None = None
    group_baselines: dict[str, Baseline] = Field(default_factory=dict)
    generation_unit: str = "generation"
    observations_file: str = "observations.csv"
    candidate_generations: list[int] = Field(default_factory=list)
    source: str = ""
    license: str = ""
    version: str = ""
    access_date: str = ""
    seed: int | None = Field(default=None, ge=0)
    checksums: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    regeneration_command: str = ""

    @field_validator("dataset_id")
    @classmethod
    def _valid_dataset_id(cls, value: str) -> str:
        if not DATASET_ID_PATTERN.fullmatch(value):
            raise ValueError(
                "dataset_id must match ^[a-z0-9][a-z0-9_-]{0,63}$"
            )
        return value

    @field_validator("observations_file")
    @classmethod
    def _observations_file_is_simple(cls, value: str) -> str:
        return _require_simple_file_name(value, "observations_file")

    @field_validator("checksums")
    @classmethod
    def _checksum_keys_are_simple(cls, value: dict[str, str]) -> dict[str, str]:
        return {
            _require_simple_file_name(name, "checksum file"): digest
            for name, digest in value.items()
        }

    @field_validator("group_baselines")
    @classmethod
    def _group_names_are_simple(cls, value: dict[str, Baseline]) -> dict[str, Baseline]:
        for name in value:
            if not GROUP_NAME_PATTERN.fullmatch(name):
                raise ValueError(f"invalid group name: {name!r}")
        return value

    @field_validator("candidate_generations")
    @classmethod
    def _candidates_ordered(cls, value: list[int]) -> list[int]:
        if any(generation < 0 for generation in value):
            raise ValueError("candidate_generations must be non-negative")
        if any(later <= earlier for earlier, later in zip(value, value[1:], strict=False)):
            raise ValueError("candidate_generations must be strictly increasing")
        return value

    @model_validator(mode="after")
    def _initial_copies_fit_population(self) -> DatasetMetadata:
        if self.initial_copies is not None and self.initial_copies > self.allele_copy_count:
            raise ValueError("initial_copies must not exceed the allele-copy count")
        return self

    @property
    def allele_copy_count(self) -> int:
        """Allele copies ``M = population_size * ploidy``."""
        return self.population_size * (2 if self.ploidy == "diploid" else 1)


class GroundTruthMetadata(BaseModel):
    """Contents of a synthetic dataset's ``ground_truth.json`` manifest.

    This manifest exists so inference can be scored against the true generating
    process. It must never be handed to inference as input.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    provenance: Provenance = Provenance.synthetic
    seed: int = Field(ge=0)
    true_generating_hypothesis: str
    true_parameters: dict[str, float] = Field(default_factory=dict)
    config: dict[str, object] = Field(default_factory=dict)
    coordinates: dict[str, str] = Field(default_factory=dict)
    code_version: str = ""
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    created_at: datetime | None = None
    observations_sha256: str | None = None
    regeneration_command: str = ""

    @model_validator(mode="after")
    def _synthetic_only(self) -> GroundTruthMetadata:
        if self.provenance is not Provenance.synthetic:
            raise ValueError("ground truth is only defined for synthetic datasets")
        return self
