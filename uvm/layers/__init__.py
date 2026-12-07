"""Stateful neural network layers and initialization utilities."""

from __future__ import annotations

from uvm.layers import init
from uvm.layers.activations import GELU, LeakyReLU, ReLU, SiLU, build_activation
from uvm.layers.blocks import ConvBNAct, ResidualBlock, SPPContext
from uvm.layers.containers import Sequential
from uvm.layers.conv import Conv2d
from uvm.layers.linear import Linear
from uvm.layers.losses import CrossEntropyLoss
from uvm.layers.normalization import BatchNorm2d, LayerNorm
from uvm.layers.pooling import MaxPool2d
from uvm.layers.shape import Flatten, UpsampleNearest2d

__all__ = [
    "BatchNorm2d",
    "Conv2d",
    "ConvBNAct",
    "CrossEntropyLoss",
    "Flatten",
    "GELU",
    "LayerNorm",
    "LeakyReLU",
    "Linear",
    "MaxPool2d",
    "ReLU",
    "ResidualBlock",
    "SPPContext",
    "Sequential",
    "SiLU",
    "UpsampleNearest2d",
    "build_activation",
    "init",
]
