"""Canonical dataset layer: schemas, integrity-checked registry, ground truth."""

from evoprobe.data.registry import (
    DatasetError,
    DatasetList,
    DatasetRecord,
    DatasetStore,
    default_data_root,
    sha256_file,
)
from evoprobe.data.schema import (
    DATASET_ID_PATTERN,
    DEFAULT_GROUP,
    GROUPED_OBSERVATION_COLUMNS,
    OBSERVATION_COLUMNS,
    Baseline,
    DatasetMetadata,
    GroundTruthMetadata,
    Observation,
    validate_observation_series,
)

__all__ = [
    "DATASET_ID_PATTERN",
    "DEFAULT_GROUP",
    "GROUPED_OBSERVATION_COLUMNS",
    "OBSERVATION_COLUMNS",
    "Baseline",
    "DatasetError",
    "DatasetList",
    "DatasetMetadata",
    "DatasetRecord",
    "DatasetStore",
    "GroundTruthMetadata",
    "Observation",
    "default_data_root",
    "sha256_file",
    "validate_observation_series",
]
