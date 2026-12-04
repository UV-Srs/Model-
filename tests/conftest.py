"""Shared pytest fixtures for UVM automated test suites."""

from __future__ import annotations

import pytest
import torch

from uvm.core import is_cuda_available, resolve_device, set_seed


@pytest.fixture(autouse=True)
def reset_seed() -> None:
    """Ensure deterministic baseline RNG state before each test."""
    set_seed(42)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.cuda tests transparently when CUDA is unavailable."""
    if is_cuda_available():
        return
    skip_cuda = pytest.mark.skip(reason="CUDA device unavailable on host")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip_cuda)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request: pytest.FixtureRequest) -> torch.device:
    """Parameterized execution device fixture covering CPU and canonical CUDA."""
    return resolve_device(str(request.param))
