"""Stateless tensor operations forming UVM's differentiable math boundary."""

from __future__ import annotations

from uvm.core.validation import assert_finite
from uvm.ops.activations import gelu, leaky_relu, relu, sigmoid, silu
from uvm.ops.boxes import box_area, box_ioa, box_iou, generalized_box_iou
from uvm.ops.conv import conv2d
from uvm.ops.fcos import (
    assign_fcos_targets,
    centerness_targets,
    decode_fcos_boxes,
    encode_fcos_targets,
    generate_grid_points,
)
from uvm.ops.linear import linear
from uvm.ops.losses import (
    binary_cross_entropy_with_logits,
    cross_entropy_loss,
    giou_loss,
    log_softmax,
    sigmoid_focal_loss,
)
from uvm.ops.nms import non_max_suppression
from uvm.ops.normalization import batch_norm2d, layer_norm
from uvm.ops.pooling import adaptive_avg_pool2d, max_pool2d
from uvm.ops.shape import flatten, upsample_nearest2d

__all__ = [
    "adaptive_avg_pool2d",
    "assert_finite",
    "assign_fcos_targets",
    "batch_norm2d",
    "binary_cross_entropy_with_logits",
    "box_area",
    "box_ioa",
    "box_iou",
    "centerness_targets",
    "conv2d",
    "cross_entropy_loss",
    "decode_fcos_boxes",
    "encode_fcos_targets",
    "flatten",
    "gelu",
    "generalized_box_iou",
    "generate_grid_points",
    "giou_loss",
    "layer_norm",
    "leaky_relu",
    "linear",
    "log_softmax",
    "max_pool2d",
    "non_max_suppression",
    "relu",
    "sigmoid",
    "sigmoid_focal_loss",
    "silu",
    "upsample_nearest2d",
]
