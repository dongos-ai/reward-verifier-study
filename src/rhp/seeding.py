"""Seeding: stable derived seeds and one call that seeds every RNG in use (SPEC 4.6).

derive_seed("train", run_seed) must give the same number on the laptop (Python 3.14, Windows) and
the GPU machine (Python 3.12, Linux), in every process. Python's hash() is salted per process for
str, so it is never used. Instead the parts are canonicalised to built-in scalars and hashed with
SHA-256 over ascii(parts): ascii() escapes every non-ASCII character, so the bytes do not depend
on the Unicode database version that decides what repr() prints raw. numpy scalars are converted
to built-ins first because their repr changed between numpy 1 and 2 (`3` became `np.int64(3)`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import numbers
import operator
import random

__all__ = ["SEED_BITS", "derive_seed", "seed_everything"]

logger = logging.getLogger(__name__)

SEED_BITS = 63  # derived seeds fit a signed 64-bit integer (torch, numpy Generator, JSON readers)

SeedPart = str | int | float | bool | None


def _canonical(part: object) -> SeedPart:
    """A built-in scalar whose ascii() is stable across Python and numpy versions."""
    if part is None or isinstance(part, bool):
        return part
    if isinstance(part, str):
        return str(part)
    if isinstance(part, numbers.Integral):  # int and numpy integers (bool was handled above)
        return int(part)
    if isinstance(part, float):  # float and numpy.float64
        return float(part)
    raise TypeError(
        f"derive_seed parts must be str, int, float, bool or None, got {type(part).__name__}; "
        "containers are rejected because their repr is not guaranteed stable (e.g. set order)"
    )


def derive_seed(*parts: object) -> int:
    """A stable 63-bit seed from the parts, e.g. derive_seed("train", 3).

    Order and type matter: derive_seed("a", 1) != derive_seed(1, "a") and derive_seed(1) !=
    derive_seed(True) != derive_seed("1"). Integers of any integral type give the same seed.
    """
    canonical = tuple(_canonical(p) for p in parts)
    digest = hashlib.sha256(ascii(canonical).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") >> (64 - SEED_BITS)


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def seed_everything(seed: int) -> tuple[str, ...]:
    """Seed Python's random, numpy's global RNG and torch (CPU and all CUDA devices) when importable.

    Returns the names of the libraries that were seeded. numpy's legacy global seed must be below
    2**32, so it receives seed % 2**32; random and torch receive the full seed.
    """
    seed = operator.index(seed)
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed must be in [0, 2**64), got {seed}")
    random.seed(seed)
    seeded = ["random"]
    if _module_available("numpy"):
        import numpy as np

        np.random.seed(seed % 2**32)
        seeded.append("numpy")
    if _module_available("torch"):
        import torch

        torch.manual_seed(seed)  # also seeds every CUDA device
        seeded.append("torch")
    logger.debug("seeded %s with %d", ", ".join(seeded), seed)
    return tuple(seeded)
