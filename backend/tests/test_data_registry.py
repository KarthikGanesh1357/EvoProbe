"""Integrity and loading tests for the filesystem dataset registry."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evoprobe.core.provenance import Provenance
from evoprobe.data.registry import DatasetError, DatasetStore, default_data_root, sha256_file


def test_repository_datasets_load_with_expected_provenance() -> None:
    listing = DatasetStore().list()
    assert listing.warnings == ()
    by_id = {record.dataset_id: record for record in listing.datasets}
    assert set(by_id) >= {"ltee-pykf-metagenomic", "example_surveillance"}
    assert by_id["ltee-pykf-metagenomic"].provenance is Provenance.real
    assert by_id["ltee-pykf-metagenomic"].provenance is Provenance.real
    assert by_id["example_surveillance"].provenance is Provenance.synthetic
    assert listing.datasets[0].provenance is Provenance.real


def test_real_dataset_observations_load_in_order() -> None:
    record = DatasetStore().get("ltee-pykf-metagenomic")
    by_group: dict[str, list[int]] = {}
    for observation in record.observations:
        by_group.setdefault(observation.group, []).append(observation.generation)
    assert all(generations == sorted(generations) for generations in by_group.values())
    assert record.observation_count == 240
    assert all(
        observation.focal_count <= observation.sample_size for observation in record.observations
    )


def test_synthetic_dataset_exposes_ground_truth() -> None:
    record = DatasetStore().get("example_surveillance")
    assert record.ground_truth is not None
    assert record.ground_truth.true_generating_hypothesis == "selection"
    assert record.ground_truth.seed == 20260101


def test_real_datasets_have_no_ground_truth() -> None:
    assert DatasetStore().get("ltee-pykf-metagenomic").ground_truth is None


def test_unknown_dataset_raises() -> None:
    with pytest.raises(DatasetError, match="unknown dataset"):
        DatasetStore().get("does_not_exist")


@pytest.mark.parametrize("dataset_id", ["../raw", "UPPER", "with space", ""])
def test_invalid_dataset_id_raises(dataset_id: str) -> None:
    with pytest.raises(DatasetError):
        DatasetStore().get(dataset_id)


def _copy_dataset(tmp_path: Path, dataset_id: str) -> Path:
    target = tmp_path / "raw" / dataset_id
    shutil.copytree(default_data_root() / "raw" / dataset_id, target)
    return target


def test_checksum_mismatch_is_rejected(tmp_path: Path) -> None:
    directory = _copy_dataset(tmp_path, "ltee-pykf-metagenomic")
    observations = directory / "observations.csv"
    observations.write_text(observations.read_text(encoding="utf-8") + "35,1,20\n")
    with pytest.raises(DatasetError, match="checksum mismatch"):
        DatasetStore(tmp_path).get("ltee-pykf-metagenomic")


def test_directory_without_metadata_is_skipped_and_unloadable(tmp_path: Path) -> None:
    (tmp_path / "raw" / "empty").mkdir(parents=True)
    listing = DatasetStore(tmp_path).list()
    assert listing.datasets == ()
    assert listing.warnings == ()
    with pytest.raises(DatasetError, match="missing metadata.json"):
        DatasetStore(tmp_path).get("empty")


def test_directory_name_must_match_dataset_id(tmp_path: Path) -> None:
    source = _copy_dataset(tmp_path, "ltee-pykf-metagenomic")
    renamed = tmp_path / "raw" / "renamed"
    renamed.mkdir()
    shutil.copy(source / "metadata.json", renamed / "metadata.json")
    with pytest.raises(DatasetError, match="does not match"):
        DatasetStore(tmp_path).get("renamed")


def test_synthetic_without_ground_truth_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "synthetic" / "example_surveillance"
    shutil.copytree(default_data_root() / "synthetic" / "example_surveillance", directory)
    (directory / "ground_truth.json").unlink()
    with pytest.raises(DatasetError, match="ground_truth"):
        DatasetStore(tmp_path).get("example_surveillance")


def test_ground_truth_on_real_dataset_is_rejected(tmp_path: Path) -> None:
    directory = _copy_dataset(tmp_path, "ltee-pykf-metagenomic")
    (directory / "ground_truth.json").write_text(
        json.dumps(
            {
                "dataset_id": "ltee-pykf-metagenomic",
                "provenance": "synthetic",
                "seed": 1,
                "true_generating_hypothesis": "drift",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="only allowed for synthetic"):
        DatasetStore(tmp_path).get("ltee-pykf-metagenomic")


def test_missing_observations_checksum_is_rejected(tmp_path: Path) -> None:
    directory = _copy_dataset(tmp_path, "ltee-pykf-metagenomic")
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["checksums"] = {}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(DatasetError, match="no checksum"):
        DatasetStore(tmp_path).get("ltee-pykf-metagenomic")


def test_default_data_root_reads_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EVOPROBE_DATA_ROOT", str(tmp_path))
    assert default_data_root() == tmp_path.resolve()


def test_grouped_dataset_loads(tmp_path: Path) -> None:
    directory = tmp_path / "raw" / "grouped"
    directory.mkdir(parents=True)
    (directory / "observations.csv").write_text(
        "generation,focal_count,sample_size,group\n"
        "1,0,2,a\n1,1,2,b\n2,1,2,a\n2,2,2,b\n",
        encoding="utf-8",
    )
    metadata = {
        "dataset_id": "grouped",
        "name": "Grouped",
        "provenance": "real",
        "population_size": 10,
        "initial_copies": 2,
        "checksums": {"observations.csv": sha256_file(directory / "observations.csv")},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    record = DatasetStore(tmp_path).get("grouped")
    assert {observation.group for observation in record.observations} == {"a", "b"}
    assert len(record.observations) == 4


@given(payload=st.binary(max_size=4096))
def test_checksum_is_deterministic(payload: bytes) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        first = root / "first.bin"
        second = root / "second.bin"
        first.write_bytes(payload)
        second.write_bytes(payload)
        assert sha256_file(first) == sha256_file(second) == sha256_file(first)
