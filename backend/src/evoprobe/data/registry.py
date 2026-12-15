"""Read-only filesystem registry over the curated ``data/`` tree.

Datasets live under ``data/raw/<dataset_id>`` (real or mixed) or
``data/synthetic/<dataset_id>`` (synthetic). Every load validates the metadata
contract, verifies file checksums, parses the observation series, and, for synthetic
datasets, loads the ground-truth manifest. Nothing here computes science; it only
guards integrity.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from evoprobe.core.provenance import Provenance
from evoprobe.data.schema import (
    DATASET_ID_PATTERN,
    GROUPED_OBSERVATION_COLUMNS,
    OBSERVATION_COLUMNS,
    DatasetMetadata,
    GroundTruthMetadata,
    Observation,
    validate_observation_series,
)

METADATA_FILE = "metadata.json"
GROUND_TRUTH_FILE = "ground_truth.json"
PROVENANCE_FILE = "PROVENANCE.md"
PARTITIONS: tuple[str, ...] = ("raw", "synthetic")


class DatasetError(ValueError):
    """A dataset is missing, malformed, or fails integrity validation."""


def default_data_root() -> Path:
    """Return the repository ``data`` directory unless explicitly overridden."""
    configured = os.environ.get("EVOPROBE_DATA_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[4] / "data"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    """A validated dataset ready for analysis."""

    metadata: DatasetMetadata
    observations: tuple[Observation, ...]
    directory: Path
    ground_truth: GroundTruthMetadata | None = None

    @property
    def dataset_id(self) -> str:
        return self.metadata.dataset_id

    @property
    def provenance(self) -> Provenance:
        return self.metadata.provenance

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
        return sha256_file(self.directory / self.metadata.observations_file)


@dataclass(frozen=True, slots=True)
class DatasetList:
    """Result of scanning the registry; invalid directories become warnings."""

    datasets: tuple[DatasetRecord, ...]
    warnings: tuple[str, ...]


def _load_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DatasetError(f"cannot read {path.name}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path.name} is not valid JSON: {exc}") from exc


def _load_metadata(directory: Path) -> DatasetMetadata:
    metadata_path = directory / METADATA_FILE
    if not metadata_path.is_file():
        raise DatasetError(f"{directory.name}: missing {METADATA_FILE}")
    try:
        metadata = DatasetMetadata.model_validate(_load_json(metadata_path))
    except ValidationError as exc:
        raise DatasetError(f"{directory.name}: invalid {METADATA_FILE}: {exc}") from exc
    if metadata.dataset_id != directory.name:
        raise DatasetError(
            f"{directory.name}: dataset_id {metadata.dataset_id!r} does not match "
            f"the directory name"
        )
    return metadata


def _verify_checksums(directory: Path, metadata: DatasetMetadata) -> None:
    if metadata.observations_file not in metadata.checksums:
        raise DatasetError(
            f"{metadata.dataset_id}: no checksum recorded for {metadata.observations_file}"
        )
    resolved_directory = directory.resolve()
    for name, expected in metadata.checksums.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(resolved_directory):
            raise DatasetError(f"{metadata.dataset_id}: checksum entry escapes the dataset")
        if not path.is_file():
            raise DatasetError(f"{metadata.dataset_id}: checksummed file {name} is missing")
        actual = sha256_file(path)
        if actual != expected:
            raise DatasetError(
                f"{metadata.dataset_id}: checksum mismatch for {name} "
                f"(expected {expected}, got {actual})"
            )


def _load_observations(directory: Path, metadata: DatasetMetadata) -> tuple[Observation, ...]:
    path = directory / metadata.observations_file
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) not in (
                OBSERVATION_COLUMNS,
                GROUPED_OBSERVATION_COLUMNS,
            ):
                raise DatasetError(
                    f"{metadata.dataset_id}: expected header "
                    f"{','.join(OBSERVATION_COLUMNS)} (optionally followed by group) "
                    f"in {metadata.observations_file}"
                )
            observations: list[Observation] = []
            for line_number, row in enumerate(reader, start=2):
                try:
                    observations.append(Observation.model_validate(row))
                except ValidationError as exc:
                    raise DatasetError(
                        f"{metadata.dataset_id}: invalid observation on line "
                        f"{line_number}: {exc}"
                    ) from exc
    except OSError as exc:
        raise DatasetError(f"{metadata.dataset_id}: cannot read observations: {exc}") from exc
    try:
        validate_observation_series(tuple(observations))
    except ValueError as exc:
        raise DatasetError(f"{metadata.dataset_id}: {exc}") from exc
    return tuple(observations)


def _load_ground_truth(directory: Path, metadata: DatasetMetadata) -> GroundTruthMetadata | None:
    path = directory / GROUND_TRUTH_FILE
    if not path.is_file():
        if metadata.provenance is Provenance.synthetic:
            raise DatasetError(
                f"{metadata.dataset_id}: synthetic datasets require {GROUND_TRUTH_FILE}"
            )
        return None
    if metadata.provenance is not Provenance.synthetic:
        raise DatasetError(
            f"{metadata.dataset_id}: {GROUND_TRUTH_FILE} is only allowed for "
            f"synthetic datasets"
        )
    try:
        ground_truth = GroundTruthMetadata.model_validate(_load_json(path))
    except ValidationError as exc:
        raise DatasetError(
            f"{metadata.dataset_id}: invalid {GROUND_TRUTH_FILE}: {exc}"
        ) from exc
    if ground_truth.dataset_id != metadata.dataset_id:
        raise DatasetError(f"{metadata.dataset_id}: ground truth names a different dataset")
    observations_checksum = metadata.checksums[metadata.observations_file]
    if (
        ground_truth.observations_sha256 is not None
        and ground_truth.observations_sha256 != observations_checksum
    ):
        raise DatasetError(
            f"{metadata.dataset_id}: ground truth was generated from different "
            f"observations"
        )
    return ground_truth


def _validate_group_baselines(
    metadata: DatasetMetadata, observations: tuple[Observation, ...]
) -> None:
    if not metadata.group_baselines:
        return
    groups = {observation.group for observation in observations}
    if set(metadata.group_baselines) != groups:
        raise DatasetError(
            f"{metadata.dataset_id}: group_baselines must name exactly the observation "
            f"groups"
        )
    for group, baseline in metadata.group_baselines.items():
        first = min(
            observation.generation
            for observation in observations
            if observation.group == group
        )
        if baseline.generation >= first:
            raise DatasetError(
                f"{metadata.dataset_id}: group {group!r} baseline must precede its "
                f"first observation"
            )


def _load_directory(directory: Path) -> DatasetRecord:
    metadata = _load_metadata(directory)
    _verify_checksums(directory, metadata)
    observations = _load_observations(directory, metadata)
    _validate_group_baselines(metadata, observations)
    ground_truth = _load_ground_truth(directory, metadata)
    return DatasetRecord(
        metadata=metadata,
        observations=observations,
        directory=directory,
        ground_truth=ground_truth,
    )


class DatasetStore:
    """Read-only registry over ``data/raw`` and ``data/synthetic``."""

    def __init__(self, data_root: Path | None = None) -> None:
        self._data_root = (data_root or default_data_root()).resolve()

    @property
    def data_root(self) -> Path:
        return self._data_root

    def list(self) -> DatasetList:
        """Load every valid dataset, reporting invalid directories as warnings."""
        datasets: list[DatasetRecord] = []
        warnings: list[str] = []
        for partition in PARTITIONS:
            partition_root = self._data_root / partition
            if not partition_root.is_dir():
                continue
            for directory in sorted(partition_root.iterdir()):
                if not directory.is_dir() or not (directory / METADATA_FILE).is_file():
                    continue
                try:
                    datasets.append(_load_directory(directory))
                except DatasetError as exc:
                    warnings.append(str(exc))
        datasets.sort(
            key=lambda record: (record.provenance is Provenance.synthetic, record.dataset_id)
        )
        return DatasetList(datasets=tuple(datasets), warnings=tuple(warnings))

    def get(self, dataset_id: str) -> DatasetRecord:
        """Load one dataset by id, searching the raw and synthetic partitions."""
        if not DATASET_ID_PATTERN.fullmatch(dataset_id):
            raise DatasetError(f"invalid dataset id: {dataset_id!r}")
        for partition in PARTITIONS:
            directory = self._data_root / partition / dataset_id
            if directory.is_dir():
                return _load_directory(directory)
        raise DatasetError(f"unknown dataset: {dataset_id}")
