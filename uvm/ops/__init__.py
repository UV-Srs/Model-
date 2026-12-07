"""Stateless tensor operations forming UVM's differentiable math boundary."""

from __future__ import annotations

from uvm.core.validation import assert_finite
from uvm.ops.activations import gelu, leaky_relu, relu, silu
from uvm.ops.conv import conv2d
from uvm.ops.linear import linear
from uvm.ops.losses import cross_entropy_loss, log_softmax
from uvm.ops.normalization import batch_norm2d, layer_norm
from uvm.ops.pooling import max_pool2d
from uvm.ops.shape import flatten, upsample_nearest2d

__all__ = [
    "assert_finite",
    "batch_norm2d",
    "conv2d",
    "cross_entropy_loss",
    "flatten",
    "gelu",
    "layer_norm",
    "leaky_relu",
    "linear",
    "log_softmax",
    "max_pool2d",
    "relu",
    "silu",
    "upsample_nearest2d",
]
