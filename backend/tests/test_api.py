from __future__ import annotations

import math

from fastapi.testclient import TestClient

from evoprobe import __version__
from evoprobe.api.main import app

client = TestClient(app)


def test_health_reports_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_meta_advertises_mvp_capabilities_and_provenance_labels() -> None:
    response = client.get("/api/v1/meta")
    assert response.status_code == 200
    body = response.json()
    assert body["provenance_labels"] == ["synthetic", "real", "mixed"]
    assert body["scientific_ready"] is False
    assert body["phase"] == "mvp-synthetic-demo"
    assert "synthetic_surveillance_demo" in body["capabilities"]
    assert "bayesian_model_comparison" in body["capabilities"]
    assert "exact_expected_information_gain" in body["capabilities"]


def test_demo_analyze_returns_complete_synthetic_workflow() -> None:
    request = {
        "generating_hypothesis": "selection",
        "population_size": 30,
        "initial_copies": 6,
        "generations": 30,
        "seed": 123,
        "selection_coefficient": 0.03,
        "observation_generations": [5, 10, 15, 20],
        "sample_size": 20,
        "candidate_generations": [22, 25, 28, 30],
        "future_sample_size": 20,
    }
    response = client.post("/api/v1/demo/analyze", json=request)
    assert response.status_code == 200
    body = response.json()
    assert body["provenance"] == "synthetic"
    assert body["run_metadata"]["seed"] == 123
    assert body["run_metadata"]["provenance"] == "synthetic"
    assert body["generating_model"] == "selection"
    assert len(body["latent_trajectory"]) == 31
    assert len(body["observations"]) == 4
    assert all(point["focal_copies"] <= 30 for point in body["latent_trajectory"])
    assert len(body["model_comparison"]) == 4
    assert {entry["hypothesis"] for entry in body["model_comparison"]} == {
        "drift",
        "selection",
        "mutation",
        "migration",
    }
    assert math.isclose(
        sum(entry["posterior"] for entry in body["model_comparison"]),
        1.0,
        rel_tol=1e-12,
    )
    assert body["parameter_grids"]["selection"] == [-0.03, -0.01, 0.01, 0.03]
    assert body["parameter_grids"]["mutation"] == [
        [0.01, 0.01],
        [0.02, 0.02],
        [0.01, 0.0],
        [0.0, 0.01],
    ]
    assert body["parameter_grids"]["migration"] == [
        [0.05, 0.2],
        [0.05, 0.8],
        [0.1, 0.2],
        [0.1, 0.8],
    ]
    assert body["parameter_grids"]["model_family_prior"] == {
        "drift": 0.25,
        "selection": 0.25,
        "mutation": 0.25,
        "migration": 0.25,
    }
    assert len(body["eig_candidates"]) == 4
    recommended = body["recommendation"]["generation"]
    assert recommended in {candidate["generation"] for candidate in body["eig_candidates"]}
    assert all(candidate["eig"] >= -1e-12 for candidate in body["eig_candidates"])
    assert body["eig_tolerances"]["tie_tolerance"] == 1e-12
    assert body["eig_tolerances"]["near_tie_tolerance"] == 1e-6
    assert any("synthetic demonstration" in caveat for caveat in body["assumptions"])
    assert any("standalone statistical models" in caveat for caveat in body["assumptions"])
    assert isinstance(body["warnings"], list)


def test_demo_analyze_rejects_candidate_before_last_observation() -> None:
    request = {
        "observation_generations": [5, 10, 15],
        "candidate_generations": [15, 16],
    }
    response = client.post("/api/v1/demo/analyze", json=request)
    assert response.status_code == 422


def test_demo_analyze_rejects_population_above_interactive_limit() -> None:
    response = client.post("/api/v1/demo/analyze", json={"population_size": 101})
    assert response.status_code == 422


def test_demo_analyze_rejects_sample_size_above_population() -> None:
    response = client.post(
        "/api/v1/demo/analyze",
        json={"population_size": 10, "sample_size": 11},
    )
    assert response.status_code == 422
