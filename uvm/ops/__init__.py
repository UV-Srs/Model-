"""Stateless tensor operations forming UVM's differentiable math boundary."""

from __future__ import annotations

from uvm.ops.activations import relu
from uvm.ops.linear import linear
from uvm.ops.shape import flatten

__all__ = [
    "flatten",
    "linear",
    "relu",
]
