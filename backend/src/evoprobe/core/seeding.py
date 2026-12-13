"""Deterministic seed derivation.

EvoProbe forbids reliance on global RNG state. Every stochastic process receives an
explicit root seed plus optional named streams. Deriving child seeds from a single root
makes runs reproducible and lets independent components (simulation, inference,
sampling) draw random numbers without hidden coupling.

No scientific computation happens here; this is reproducibility infrastructure.
"""

from __future__ import annotations

import hashlib

import numpy as np

from evoprobe.core.validation import require_integer

StreamLabel = str | int


def _label_to_entropy(label: StreamLabel) -> int:
    """Map a stream label to a stable non-negative integer.

    Python's built-in ``hash`` is salted per process, so we use SHA-256 to guarantee the
    same label maps to the same integer across processes and machines.
    """
    if isinstance(label, int):
        if label < 0:
            raise ValueError("integer stream labels must be non-negative")
        return label
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _entropy(root_seed: int, stream: tuple[StreamLabel, ...]) -> list[int]:
    seed = require_integer(root_seed, "root_seed")
    if seed < 0:
        raise ValueError("root_seed must be non-negative")
    return [seed, *(_label_to_entropy(label) for label in stream)]


def derive_seed(root_seed: int, *stream: StreamLabel) -> int:
    """Derive a stable 32-bit child seed from a root seed and ordered stream labels."""
    sequence = np.random.SeedSequence(_entropy(root_seed, stream))
    state = sequence.generate_state(1, dtype=np.uint32)
    return int(state[0])


def make_rng(root_seed: int, *stream: StreamLabel) -> np.random.Generator:
    """Create a seeded NumPy generator; equal arguments always yield equal streams."""
    return np.random.default_rng(np.random.SeedSequence(_entropy(root_seed, stream)))
