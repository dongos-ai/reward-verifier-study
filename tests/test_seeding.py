"""Tests for rhp.seeding: stable derived seeds and seed_everything."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

import rhp
from rhp import seeding
from rhp.seeding import SEED_BITS, derive_seed, seed_everything


def test_derive_seed_is_pinned_and_follows_the_documented_formula():
    # pinned values: changing them would silently change every split and run seed
    assert derive_seed("train", 0) == 5053647422441284027
    assert derive_seed("train", 1) == 1490745665066879061
    assert derive_seed() == 1665333220245342802
    assert derive_seed("\N{LATIN SMALL LETTER E WITH ACUTE}", 1.5, None, True) == 1150976072979795389
    # the formula: sha256 over ascii() of the canonical tuple, top 63 bits of the first 8 bytes
    digest = hashlib.sha256(b"('train', 0)").digest()
    assert derive_seed("train", 0) == int.from_bytes(digest[:8], "big") >> 1
    digest = hashlib.sha256(b"('\\xe9', 1.5, None, True)").digest()  # non-ASCII is escaped
    assert derive_seed("\N{LATIN SMALL LETTER E WITH ACUTE}", 1.5, None, True) == int.from_bytes(digest[:8], "big") >> 1


def test_derive_seed_range_order_and_type_sensitivity():
    seeds = {derive_seed("train", s) for s in range(1000)}
    assert len(seeds) == 1000
    assert all(0 <= s < 2**SEED_BITS for s in seeds)
    assert derive_seed("a", 1) != derive_seed(1, "a")
    assert len({derive_seed(1), derive_seed(True), derive_seed("1"), derive_seed(1.0)}) == 4
    assert derive_seed("train", 0) != derive_seed("test", 0)


def test_numpy_scalars_seed_like_builtins():
    np = pytest.importorskip("numpy")
    assert derive_seed("train", np.int64(3)) == derive_seed("train", 3)
    assert derive_seed(np.uint8(7)) == derive_seed(7)
    assert derive_seed(np.float64(0.5)) == derive_seed(0.5)


@pytest.mark.parametrize("bad", [[1], (1,), {1}, {"a": 1}, object(), b"x"])
def test_derive_seed_rejects_values_without_a_stable_repr(bad):
    with pytest.raises(TypeError):
        derive_seed("train", bad)


def test_derive_seed_does_not_depend_on_the_process_hash_salt():
    code = "from rhp.seeding import derive_seed; print(derive_seed('train', 7), derive_seed('verifier', 'gold', 2))"
    src = str(Path(rhp.__file__).resolve().parents[1])
    outputs = set()
    for hash_seed in ("1", "2", "random"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": src}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outputs.add(out.stdout.strip())
    assert outputs == {f"{derive_seed('train', 7)} {derive_seed('verifier', 'gold', 2)}"}


def _draws() -> tuple:
    np = pytest.importorskip("numpy")
    return tuple(random.random() for _ in range(3)), tuple(np.random.rand(3))


def test_seed_everything_makes_random_and_numpy_reproducible(monkeypatch):
    # torch is checked separately (it may be absent, or mid-install, on the laptop)
    def available(name: str) -> bool:
        return name != "torch" and importlib.util.find_spec(name) is not None

    monkeypatch.setattr(seeding, "_module_available", available)
    assert seed_everything(123) == ("random", "numpy")
    first = _draws()
    seed_everything(123)
    assert _draws() == first
    seed_everything(124)
    assert _draws() != first
    big = derive_seed("train", 0)  # 63-bit seeds work although numpy's legacy seed is 32-bit
    seed_everything(big)
    again = _draws()
    seed_everything(big)
    assert _draws() == again


def test_seed_everything_skips_missing_libraries(monkeypatch):
    monkeypatch.setattr(seeding, "_module_available", lambda name: False)
    assert seed_everything(5) == ("random",)
    a = random.random()
    seed_everything(5)
    assert random.random() == a


@pytest.mark.parametrize(("seed", "error"), [(-1, ValueError), (2**64, ValueError), (1.5, TypeError), ("3", TypeError)])
def test_seed_everything_validates_the_seed(seed, error):
    with pytest.raises(error):
        seed_everything(seed)


@pytest.mark.torch
def test_seed_everything_seeds_torch():
    import torch

    assert "torch" in seed_everything(2024)
    first = torch.rand(3)
    seed_everything(2024)
    assert torch.equal(torch.rand(3), first)
