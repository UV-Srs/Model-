"""Stateful neural network layers and initialization utilities."""

from __future__ import annotations

from uvm.layers import init
from uvm.layers.activations import (
    GELU,
    LeakyReLU,
    ReLU,
    Sigmoid,
    SiLU,
    Softplus,
    build_activation,
)
from uvm.layers.blocks import ConvBNAct, ResidualBlock, SPPContext
from uvm.layers.containers import Sequential
from uvm.layers.conv import Conv2d
from uvm.layers.linear import Linear
from uvm.layers.losses import BCEWithLogitsLoss, CrossEntropyLoss, FocalLoss, GIoULoss
from uvm.layers.normalization import BatchNorm2d, LayerNorm
from uvm.layers.pooling import AdaptiveAvgPool2d, MaxPool2d
from uvm.layers.shape import Flatten, UpsampleNearest2d

__all__ = [
    "AdaptiveAvgPool2d",
    "BCEWithLogitsLoss",
    "BatchNorm2d",
    "Conv2d",
    "ConvBNAct",
    "CrossEntropyLoss",
    "Flatten",
    "FocalLoss",
    "GELU",
    "GIoULoss",
    "LayerNorm",
    "LeakyReLU",
    "Linear",
    "MaxPool2d",
    "ReLU",
    "ResidualBlock",
    "SPPContext",
    "Sequential",
    "SiLU",
    "Sigmoid",
    "Softplus",
    "UpsampleNearest2d",
    "build_activation",
    "init",
]
