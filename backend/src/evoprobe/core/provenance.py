"""Provenance and run-metadata contracts.

Every dataset, figure, and API response in EvoProbe must declare its provenance so that
synthetic demonstrations are never confused with real biological evidence. These are
transport contracts only; they contain no scientific computation.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Provenance(StrEnum):
    """Where a result's underlying data came from."""

    synthetic = "synthetic"
    real = "real"
    mixed = "mixed"


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


class RunMetadata(BaseModel):
    """Reproducibility envelope attached to scientific outputs.

    Scientific results are only valid when this envelope is present, because it records
    the seed and versions needed to reproduce them.
    """

    provenance: Provenance
    seed: int
    model_version: str
    code_version: str
    created_at: datetime = Field(default_factory=utc_now)
    config: dict[str, object] = Field(default_factory=dict)
