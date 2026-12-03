"""Shared pytest configuration.

Tests whose hardware/software prerequisites are missing are skipped, never failed:
  * marker ``torch``: needs torch, transformers, trl and peft to be importable
  * marker ``gpu``:   needs a CUDA device (implies torch)
"""
from __future__ import annotations

import importlib.util

import pytest

_TORCH_STACK = ("torch", "transformers", "trl", "peft")


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _cuda_available() -> bool:
    if not _has("torch"):
        return False
    import torch

    return bool(torch.cuda.is_available())


def pytest_collection_modifyitems(config, items):
    have_torch = all(_has(m) for m in _TORCH_STACK)
    # importing torch costs ~10 s on the laptop: only probe CUDA when a gpu-marked test was collected
    wants_gpu = any("gpu" in item.keywords for item in items)
    have_gpu = have_torch and wants_gpu and _cuda_available()
    skip_torch = pytest.mark.skip(reason="torch/transformers/trl/peft not importable here")
    skip_gpu = pytest.mark.skip(reason="no CUDA GPU available")
    for item in items:
        if "torch" in item.keywords and not have_torch:
            item.add_marker(skip_torch)
        if "gpu" in item.keywords and not have_gpu:
            item.add_marker(skip_gpu)
