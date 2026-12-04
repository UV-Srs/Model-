"""Stateless tensor operations forming UVM's differentiable math boundary."""

from __future__ import annotations

from uvm.core.validation import assert_finite
from uvm.ops.activations import relu
from uvm.ops.conv import conv2d
from uvm.ops.linear import linear
from uvm.ops.losses import cross_entropy_loss, log_softmax
from uvm.ops.pooling import max_pool2d
from uvm.ops.shape import flatten

__all__ = [
    "assert_finite",
    "conv2d",
    "cross_entropy_loss",
    "flatten",
    "linear",
    "log_softmax",
    "max_pool2d",
    "relu",
]
