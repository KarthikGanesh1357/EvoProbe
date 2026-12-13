"""Strict runtime validation helpers shared across the backend."""

from __future__ import annotations

import math
import numbers


def require_integer(value: object, name: str) -> int:
    """Return ``value`` as a Python ``int``, rejecting booleans and non-integers.

    ``bool`` is a subclass of ``int`` and a float can be numerically integral, so both are
    rejected explicitly. Accepting either would silently coerce scientific inputs.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def require_finite_real(value: object, name: str) -> float:
    """Return ``value`` as a finite Python ``float``, rejecting booleans and non-reals."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result
