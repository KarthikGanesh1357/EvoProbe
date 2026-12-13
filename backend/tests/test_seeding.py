from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evoprobe.core.seeding import derive_seed, make_rng


@given(st.integers(min_value=0, max_value=2**31 - 1), st.text())
def test_derived_seed_is_stable(root_seed: int, label: str) -> None:
    assert derive_seed(root_seed, label) == derive_seed(root_seed, label)


def test_rng_is_reproducible_for_equal_arguments() -> None:
    first = make_rng(42, "simulation").random(5)
    second = make_rng(42, "simulation").random(5)
    assert (first == second).all()


def test_different_streams_diverge() -> None:
    assert derive_seed(42, "simulation") != derive_seed(42, "inference")
    assert derive_seed(42, "simulation") != derive_seed(43, "simulation")


def test_stream_order_matters() -> None:
    assert derive_seed(42, "a", "b") != derive_seed(42, "b", "a")


@pytest.mark.parametrize("bad_seed", [-1])
def test_negative_root_seed_is_rejected(bad_seed: int) -> None:
    with pytest.raises(ValueError):
        derive_seed(bad_seed)


@pytest.mark.parametrize("bad_seed", [1.5, 10.0, True])
def test_non_integer_root_seed_is_rejected(bad_seed: object) -> None:
    with pytest.raises(TypeError, match="root_seed must be an integer"):
        derive_seed(bad_seed)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="root_seed must be an integer"):
        make_rng(bad_seed)  # type: ignore[arg-type]


def test_negative_integer_label_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_rng(0, -1)
