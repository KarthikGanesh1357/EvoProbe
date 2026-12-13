from __future__ import annotations

from datetime import UTC

import pytest
from pydantic import ValidationError

from evoprobe.core.provenance import Provenance, RunMetadata


def test_provenance_has_the_three_required_labels() -> None:
    assert {p.value for p in Provenance} == {"synthetic", "real", "mixed"}


def test_run_metadata_requires_provenance_and_seed() -> None:
    with pytest.raises(ValidationError):
        RunMetadata.model_validate({"model_version": "0.0.0", "code_version": "test"})


def test_run_metadata_created_at_is_timezone_aware() -> None:
    meta = RunMetadata(
        provenance=Provenance.synthetic,
        seed=1,
        model_version="0.0.0",
        code_version="test",
    )
    assert meta.created_at.tzinfo is not None
    assert meta.created_at.utcoffset() == UTC.utcoffset(None)
