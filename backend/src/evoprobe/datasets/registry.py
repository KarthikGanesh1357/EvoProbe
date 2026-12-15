"""Filesystem-backed dataset registry with provenance and checksum validation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evoprobe.core.provenance import Provenance
from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.inference.hmm import Observation

MAX_DATASETS = 100
MAX_OBSERVATIONS = 50
MAX_CANDIDATES = 8
MAX_POPULATION_SIZE = 100
MAX_GENERATION = 10_000
MAX_SAMPLE_SIZE = 1_000_000
MAX_CANDIDATE_HORIZON = 120
DATASET_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class DatasetError(ValueError):
    """A dataset is missing, malformed, or fails provenance validation."""


class BaselineMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation: int = Field(default=0, ge=0)
    focal_count: int = Field(ge=0)
    sample_size: int = Field(gt=0, le=MAX_SAMPLE_SIZE)


class DatasetMetadataFile(BaseModel):
    """Schema for a dataset's ``metadata.json`` file."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: str
    description: str = ""
    provenance: Provenance
    organism: str = "Escherichia coli"
    ploidy: Literal["haploid"] = "haploid"
    population_size: int = Field(gt=0, le=MAX_POPULATION_SIZE)
    initial_copies: int | None = Field(default=None, ge=0)
    baseline: BaselineMetadata | None = None
    source: str = ""
    license: str = ""
    version: str = ""
    access_date: str = ""
    generation_unit: str = "generation"
    observations_file: str = "observations.csv"
    candidate_generations: list[int] = Field(default_factory=list, max_length=MAX_CANDIDATES)
    notes: list[str] = Field(default_factory=list, max_length=50)
    checksums: dict[str, str] = Field(default_factory=dict)
    seed: int | None = Field(default=None, ge=0)
    regeneration_command: str = ""


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    """A validated dataset ready for backend analysis."""

    dataset_id: str
    name: str
    description: str
    provenance: Provenance
    organism: str
    ploidy: str
    population_size: int
    allele_copy_count: int
    initial_copies: int | None
    baseline_focal_count: int | None
    baseline_sample_size: int | None
    observations: tuple[Observation, ...]
    source: str
    license: str
    version: str
    access_date: str
    generation_unit: str
    candidate_generations: tuple[int, ...]
    notes: tuple[str, ...]
    checksums: dict[str, str]
    seed: int
    regeneration_command: str
    directory: Path

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def first_generation(self) -> int:
        return self.observations[0].generation

    @property
    def last_generation(self) -> int:
        return self.observations[-1].generation

    @property
    def observations_sha256(self) -> str:
        return self.checksums["observations.csv"]


@dataclass(frozen=True, slots=True)
class DatasetList:
    datasets: tuple[DatasetRecord, ...]
    warnings: tuple[str, ...]


def default_data_root() -> Path:
    """Return the repository ``data`` directory unless explicitly overridden."""
    configured = os.environ.get("EVOPROBE_DATA_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[4] / "data"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_non_empty(value: str, name: str) -> str:
    if not value.strip():
        raise DatasetError(f"{name} must be a non-empty string")
    return value.strip()


class DatasetStore:
    """Read-only registry over ``data/raw`` and ``data/synthetic``."""

    def __init__(self, data_root: Path | None = None) -> None:
        self._data_root = (data_root or default_data_root()).resolve()

    @property
    def data_root(self) -> Path:
        return self._data_root

    def list(self) -> DatasetList:
        datasets: list[DatasetRecord] = []
        warnings: list[str] = []
        for partition in ("raw", "synthetic"):
            partition_root = self._data_root / partition
            if not partition_root.is_dir():
                continue
            for directory in sorted(partition_root.iterdir()):
                if not directory.is_dir() or not (directory / "metadata.json").is_file():
                    continue
                try:
                    datasets.append(self._load_directory(directory))
                except DatasetError as exc:
                    warnings.append(f"{directory.name}: {exc}")
                if len(datasets) > MAX_DATASETS:
                    raise DatasetError(f"dataset registry may contain at most {MAX_DATASETS}")
        datasets.sort(key=lambda record: (record.provenance != Provenance.real, record.dataset_id))
        return DatasetList(datasets=tuple(datasets), warnings=tuple(warnings))

    def get(self, dataset_id: str) -> DatasetRecord:
        if not DATASET_ID_PATTERN.fullmatch(dataset_id):
            raise DatasetError("invalid dataset id")
        for partition in ("raw", "synthetic"):
            directory = self._data_root / partition / dataset_id
            if directory.is_dir():
                return self._load_directory(directory)
        raise DatasetError(f"unknown dataset: {dataset_id}")

    def _load_directory(self, directory: Path) -> DatasetRecord:
        metadata_path = directory / "metadata.json"
        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"cannot read metadata.json: {exc}") from exc
        try:
            metadata = DatasetMetadataFile.model_validate(raw)
        except ValidationError as exc:
            raise DatasetError(f"invalid metadata.json: {exc}") from exc
        if not DATASET_ID_PATTERN.fullmatch(metadata.dataset_id):
            raise DatasetError("metadata.dataset_id has invalid characters")
        if metadata.dataset_id != directory.name:
            raise DatasetError("metadata.dataset_id must match the dataset folder name")
        if metadata.provenance is Provenance.real:
            self._validate_real_provenance(directory, metadata)
        if metadata.provenance is Provenance.synthetic:
            ground_truth = directory / "ground_truth.json"
            if not ground_truth.is_file():
                raise DatasetError("synthetic datasets require ground_truth.json")

        observations_path = directory / metadata.observations_file
        if not observations_path.is_file():
            raise DatasetError(f"missing {metadata.observations_file}")
        expected_checksum = metadata.checksums.get(metadata.observations_file)
        if expected_checksum is None:
            raise DatasetError(
                f"checksums must include {metadata.observations_file} (sha256)"
            )
        actual_checksum = _sha256(observations_path)
        if actual_checksum != expected_checksum.lower():
            raise DatasetError(
                f"checksum mismatch for {metadata.observations_file}: "
                f"expected {expected_checksum}, got {actual_checksum}"
            )

        baseline = metadata.baseline
        if baseline is None and metadata.initial_copies is None:
            raise DatasetError("provide baseline metadata or initial_copies")
        if baseline is not None:
            if baseline.generation != 0:
                raise DatasetError("baseline.generation must be 0")
            if baseline.focal_count > baseline.sample_size:
                raise DatasetError("baseline.focal_count must not exceed sample_size")
        if metadata.initial_copies is not None and (
            metadata.initial_copies > metadata.population_size
        ):
            raise DatasetError("initial_copies must not exceed population_size")

        observations = self._load_observations(observations_path)
        candidate_generations = self._candidate_generations(
            metadata,
            last_generation=observations[-1].generation,
        )
        initial_copies = metadata.initial_copies
        if initial_copies is None and baseline is not None:
            initial_copies = round(
                baseline.focal_count / baseline.sample_size * metadata.population_size
            )
            initial_copies = min(metadata.population_size, max(0, initial_copies))

        return DatasetRecord(
            dataset_id=metadata.dataset_id,
            name=_require_non_empty(metadata.name, "name"),
            description=metadata.description.strip(),
            provenance=metadata.provenance,
            organism=_require_non_empty(metadata.organism, "organism"),
            ploidy=metadata.ploidy,
            population_size=metadata.population_size,
            allele_copy_count=metadata.population_size,
            initial_copies=initial_copies,
            baseline_focal_count=None if baseline is None else baseline.focal_count,
            baseline_sample_size=None if baseline is None else baseline.sample_size,
            observations=observations,
            source=metadata.source.strip(),
            license=metadata.license.strip(),
            version=metadata.version.strip(),
            access_date=metadata.access_date.strip(),
            generation_unit=_require_non_empty(metadata.generation_unit, "generation_unit"),
            candidate_generations=candidate_generations,
            notes=tuple(note.strip() for note in metadata.notes if note.strip()),
            checksums={name: value.lower() for name, value in metadata.checksums.items()},
            seed=metadata.seed or 0,
            regeneration_command=metadata.regeneration_command.strip(),
            directory=directory,
        )

    def _validate_real_provenance(
        self,
        directory: Path,
        metadata: DatasetMetadataFile,
    ) -> None:
        for name in ("source", "license", "version", "access_date"):
            value = getattr(metadata, name)
            if not value.strip():
                raise DatasetError(f"real datasets require metadata.{name}")
        if not (directory / "PROVENANCE.md").is_file():
            raise DatasetError("real datasets require PROVENANCE.md")

    def _load_observations(self, path: Path) -> tuple[Observation, ...]:
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    raise DatasetError("observations file has no header")
                required = {"generation", "focal_count", "sample_size"}
                missing = required - set(reader.fieldnames)
                if missing:
                    raise DatasetError(
                        f"observations file is missing columns: {sorted(missing)}"
                    )
                observations: list[Observation] = []
                previous = 0
                for row_number, row in enumerate(reader, start=2):
                    try:
                        generation = int(row["generation"])
                        focal_count = int(row["focal_count"])
                        sample_size = int(row["sample_size"])
                    except (TypeError, ValueError) as exc:
                        raise DatasetError(
                            f"observation row {row_number} has non-integer values"
                        ) from exc
                    if generation <= 0 or generation > MAX_GENERATION:
                        raise DatasetError(
                            f"observation row {row_number} generation must be "
                            f"between 1 and {MAX_GENERATION}"
                        )
                    if generation <= previous:
                        raise DatasetError("observation generations must be strictly increasing")
                    if sample_size <= 0 or sample_size > MAX_SAMPLE_SIZE:
                        raise DatasetError(
                            f"observation row {row_number} sample_size is out of range"
                        )
                    if focal_count < 0 or focal_count > sample_size:
                        raise DatasetError(
                            f"observation row {row_number} focal_count must be "
                            f"between 0 and sample_size"
                        )
                    observations.append(
                        Observation(
                            generation=generation,
                            focal_count=focal_count,
                            sample_size=sample_size,
                        )
                    )
                    previous = generation
        except OSError as exc:
            raise DatasetError(f"cannot read observations file: {exc}") from exc
        if not observations:
            raise DatasetError("observations file has no data rows")
        if len(observations) > MAX_OBSERVATIONS:
            raise DatasetError(f"at most {MAX_OBSERVATIONS} observations are supported")
        return tuple(observations)

    def _candidate_generations(
        self,
        metadata: DatasetMetadataFile,
        *,
        last_generation: int,
    ) -> tuple[int, ...]:
        values = metadata.candidate_generations
        if not values:
            values = [
                last_generation + offset
                for offset in (5, 10, 15, 20)
                if last_generation + offset <= MAX_GENERATION
            ]
        if not values:
            raise DatasetError("dataset needs at least one future candidate generation")
        if len(values) > MAX_CANDIDATES:
            raise DatasetError(f"candidate_generations may contain at most {MAX_CANDIDATES}")
        converted = tuple(require_integer(value, "candidate_generation") for value in values)
        if len(set(converted)) != len(converted):
            raise DatasetError("candidate_generations must be unique")
        if list(converted) != sorted(converted):
            raise DatasetError("candidate_generations must be strictly increasing")
        if converted[0] <= last_generation:
            raise DatasetError("candidate_generations must be after the final observation")
        if converted[-1] > last_generation + MAX_CANDIDATE_HORIZON:
            raise DatasetError(
                f"candidate_generations must be within {MAX_CANDIDATE_HORIZON} "
                f"{metadata.generation_unit}s of the final observation"
            )
        return converted


DatasetRegistry = DatasetStore


def validate_metadata_document(raw: dict[str, object]) -> DatasetMetadataFile:
    """Public helper used by ingestion scripts and tests."""
    try:
        return DatasetMetadataFile.model_validate(raw)
    except ValidationError as exc:
        raise DatasetError(str(exc)) from exc


def checksum_for(path: Path) -> str:
    """Return a lowercase SHA-256 checksum for a dataset file."""
    return _sha256(path)


def validate_probability(value: float, name: str) -> float:
    """Small shared helper for callers building metadata programmatically."""
    probability = require_finite_real(value, name)
    if probability < 0.0 or probability > 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return probability


__all__ = [
    "DatasetError",
    "DatasetList",
    "DatasetMetadataFile",
    "DatasetRecord",
    "DatasetRegistry",
    "DatasetStore",
    "MAX_CANDIDATE_HORIZON",
    "MAX_CANDIDATES",
    "MAX_GENERATION",
    "MAX_OBSERVATIONS",
    "MAX_POPULATION_SIZE",
    "checksum_for",
    "default_data_root",
    "validate_metadata_document",
]

