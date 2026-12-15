"""Contract tests for the reformed API endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evoprobe.api.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root_points_at_docs_and_health() -> None:
    body = client.get("/").json()
    assert body["docs"] == "/docs"
    assert body["health"] == "/health"
    assert body["datasets"] == "/api/v1/datasets"


def test_spa_mount_serves_index_and_assets(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from evoprobe.api.main import _mount_frontend

    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>ui</html>", encoding="utf-8")
    (tmp_path / "assets" / "app.js").write_text("console.log('x')", encoding="utf-8")
    application = FastAPI()
    _mount_frontend(application, tmp_path)
    spa_client = TestClient(application)
    assert spa_client.get("/assets/app.js").text == "console.log('x')"
    assert "ui" in spa_client.get("/").text
    assert "ui" in spa_client.get("/some/client/route").text


def test_meta_declares_not_scientifically_ready() -> None:
    body = client.get("/api/v1/meta").json()
    assert body["scientific_ready"] is False
    assert set(body["provenance_labels"]) == {"synthetic", "real", "mixed"}
    assert "hierarchical_replicates" in body["capabilities"]


def test_lists_committed_datasets() -> None:
    response = client.get("/api/v1/datasets")
    assert response.status_code == 200
    ids = {entry["dataset_id"] for entry in response.json()}
    assert {"ltee-pykf-metagenomic", "example_surveillance"} <= ids


def test_dataset_detail_is_grouped() -> None:
    body = client.get("/api/v1/datasets/ltee-pykf-metagenomic").json()
    assert body["provenance"] == "real"
    assert body["group_count"] == 12
    assert len(body["group_baselines"]) == 12
    assert body["observations"][0]["group"]
    assert body["has_ground_truth"] is False


def test_synthetic_dataset_detail_exposes_ground_truth_flag() -> None:
    body = client.get("/api/v1/datasets/example_surveillance").json()
    assert body["provenance"] == "synthetic"
    assert body["has_ground_truth"] is True


def test_unknown_dataset_is_404() -> None:
    assert client.get("/api/v1/datasets/nope").status_code == 404


def test_analyze_real_dataset() -> None:
    response = client.post(
        "/api/v1/analyze", json={"dataset_id": "ltee-pykf-metagenomic"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["provenance"] == "real"
    assert body["groups"] == 12
    assert sum(entry["posterior"] for entry in body["comparison"]) == pytest.approx(1.0)
    assert body["diagnostics"]["warnings"]
    assert any("not biological validation" in warning for warning in body["warnings"])


def test_analyze_with_design_prior_zeroes_migration() -> None:
    response = client.post(
        "/api/v1/analyze",
        json={
            "dataset_id": "ltee-pykf-metagenomic",
            "family_prior": {
                "drift": 1.0 / 3.0,
                "selection": 1.0 / 3.0,
                "mutation": 1.0 / 3.0,
                "migration": 0.0,
            },
        },
    )
    assert response.status_code == 200
    body = response.json()
    migration = next(
        entry for entry in body["comparison"] if entry["hypothesis"] == "migration"
    )
    assert migration["posterior"] == 0.0


def test_analyze_rejects_population_smaller_than_initial_copies() -> None:
    response = client.post(
        "/api/v1/analyze",
        json={"dataset_id": "ltee-pykf-metagenomic", "allele_copy_count": 5},
    )
    assert response.status_code == 400


def test_sampling_recommendation_on_flat_dataset() -> None:
    response = client.post(
        "/api/v1/sampling/recommend", json={"dataset_id": "example_surveillance"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["recommended_generation"] in {40, 45, 50}
    assert len(body["candidates"]) == 3


def test_sampling_rejects_grouped_dataset() -> None:
    response = client.post(
        "/api/v1/sampling/recommend", json={"dataset_id": "ltee-pykf-metagenomic"}
    )
    assert response.status_code == 400


def test_combined_analysis_on_flat_dataset() -> None:
    response = client.post(
        "/api/v1/combined/analyze", json={"dataset_id": "example_surveillance"}
    )
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["all_off_posterior"] <= 1.0
    assert set(body["mechanism_probabilities"]) == {"mutation", "migration", "selection"}


def test_combined_rejects_grouped_dataset() -> None:
    response = client.post(
        "/api/v1/combined/analyze", json={"dataset_id": "ltee-pykf-metagenomic"}
    )
    assert response.status_code == 400
