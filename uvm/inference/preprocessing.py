"""Standalone Vision preprocessing replay for UVM Deploy v0.1 inference.

Purpose:
    Replay ``preprocessing_config.json`` (``VisionInputSpec``) on raw tensors,
    ``VisionImage``, or ``VisionImageBatch`` inputs without importing
    ``uvm.data`` or ``uvm.training``.

Public Interfaces:
    - ``PreprocessedInferenceBatch``
    - ``prepare_inference_inputs``

Dependencies:
    ``dataclasses``, ``math``, ``torch``, ``uvm.core.*``, ``uvm.vision.*``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.validation import assert_finite
from uvm.vision.core import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)
from uvm.vision.inputs import VisionImage, VisionImageBatch


@dataclass(frozen=True)
class PreprocessedInferenceBatch:
    """Validated model-ready tensor batch paired with coordinate restoration metadata."""

    tensor: torch.Tensor
    original_sizes_hw: tuple[tuple[int, int], ...]
    valid_regions: tuple[tuple[int, int, int, int], ...]
    scale_factors_yx: tuple[tuple[float, float], ...]


def _resize_nchw_bilinear(tensor: torch.Tensor, *, target_hw: tuple[int, int]) -> torch.Tensor:
    """Pure-PyTorch bilinear resize for ``(N, C, H, W)`` float tensors (no ``torch.nn``)."""
    h_dst, w_dst = target_hw
    _, _, h_src, w_src = tensor.shape
    if (h_src, w_src) == (h_dst, w_dst):
        return tensor
    work = (
        tensor.to(dtype=torch.float32)
        if tensor.dtype in (torch.float16, torch.bfloat16)
        else tensor
    )
    dev = work.device
    scale_y = float(h_src) / float(h_dst)
    scale_x = float(w_src) / float(w_dst)
    fy = (torch.arange(h_dst, device=dev, dtype=work.dtype) + 0.5) * scale_y - 0.5
    fx = (torch.arange(w_dst, device=dev, dtype=work.dtype) + 0.5) * scale_x - 0.5
    fy = torch.clamp(fy, 0.0, float(max(h_src - 1, 0)))
    fx = torch.clamp(fx, 0.0, float(max(w_src - 1, 0)))

    y0 = fy.floor().long()
    x0 = fx.floor().long()
    y1 = torch.clamp(y0 + 1, max=h_src - 1)
    x1 = torch.clamp(x0 + 1, max=w_src - 1)
    wy = (fy - y0.to(work.dtype)).view(1, 1, h_dst, 1)
    wx = (fx - x0.to(work.dtype)).view(1, 1, 1, w_dst)

    v00 = work[:, :, y0, :][:, :, :, x0]
    v01 = work[:, :, y0, :][:, :, :, x1]
    v10 = work[:, :, y1, :][:, :, :, x0]
    v11 = work[:, :, y1, :][:, :, :, x1]
    out = (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    )
    return out.to(dtype=tensor.dtype) if out.dtype != tensor.dtype else out


def _coerce_to_image_batch(
    inputs: torch.Tensor | VisionImage | VisionImageBatch,
    *,
    input_spec: VisionInputSpec | None,
) -> VisionImageBatch:
    if isinstance(inputs, VisionImage):
        inputs.validate()
        return inputs.to_batch()
    if isinstance(inputs, VisionImageBatch):
        inputs.validate()
        return inputs
    if not isinstance(inputs, torch.Tensor):
        raise UVMConfigError(
            "Inference inputs must be torch.Tensor, VisionImage, or VisionImageBatch; "
            f"got {type(inputs).__name__}."
        )
    if inputs.ndim not in (3, 4):
        raise UVMShapeError(
            f"Raw tensor inference input must be 3D (CHW) or 4D (NCHW), got {tuple(inputs.shape)}."
        )
    t = inputs.unsqueeze(0) if inputs.ndim == 3 else inputs
    if input_spec is not None:
        if t.shape[1] != input_spec.num_channels:
            raise UVMShapeError(
                f"Input tensor channel count {t.shape[1]} mismatches bundle "
                f"num_channels={input_spec.num_channels}."
            )
        semantics = input_spec.channel_semantics
        if t.dtype == torch.uint8:
            policy = PixelRangePolicy.UINT8_0_255
        elif input_spec.range_policy == PixelRangePolicy.NORMALIZED_FLOAT:
            # Raw float tensors under NORMALIZED_FLOAT are treated as already normalized.
            policy = PixelRangePolicy.NORMALIZED_FLOAT
        else:
            policy = input_spec.range_policy
        return VisionImageBatch(
            tensor=t,
            channel_semantics=semantics,
            range_policy=policy,
            layout=ImageLayout.NCHW,
            normalization=(
                input_spec.normalization
                if policy == PixelRangePolicy.NORMALIZED_FLOAT
                else None
            ),
        )

    c = int(t.shape[1])
    semantics = ChannelSemantics.GRAYSCALE if c == 1 else ChannelSemantics.RGB
    policy = PixelRangePolicy.UINT8_0_255 if t.dtype == torch.uint8 else PixelRangePolicy.FLOAT_0_1
    return VisionImageBatch(
        tensor=t,
        channel_semantics=semantics,
        range_policy=policy,
        layout=ImageLayout.NCHW,
    )


def prepare_inference_inputs(
    inputs: torch.Tensor | VisionImage | VisionImageBatch,
    *,
    input_spec: VisionInputSpec | None,
    target_size_hw: tuple[int, int] | None,
    expected_dtype: torch.dtype,
    target_device: torch.device,
) -> PreprocessedInferenceBatch:
    """Validate, normalize, resize/pad, and move inference inputs onto ``target_device``.

    Note:
        When ``input_spec.range_policy == PixelRangePolicy.NORMALIZED_FLOAT``,
        raw floating-point ``torch.Tensor`` inputs are assumed to already be
        normalized with ``input_spec.normalization`` and are not normalized a
        second time. Raw ``uint8`` tensors (and unnormalized ``VisionImage`` /
        ``VisionImageBatch`` inputs) are converted and normalized automatically.
    """
    batch = _coerce_to_image_batch(inputs, input_spec=input_spec)
    if batch.layout != ImageLayout.NCHW:
        batch = batch.to_nchw()

    if input_spec is not None:
        if batch.channels != input_spec.num_channels:
            raise UVMShapeError(
                f"Input channel count {batch.channels} mismatches expected "
                f"{input_spec.num_channels}."
            )
        if batch.channel_semantics != input_spec.channel_semantics:
            raise UVMDataValidationError(
                f"Input channel_semantics {batch.channel_semantics.value!r} mismatches expected "
                f"{input_spec.channel_semantics.value!r}."
            )

        if input_spec.normalization is not None:
            if batch.range_policy == PixelRangePolicy.NORMALIZED_FLOAT:
                if batch.normalization != input_spec.normalization:
                    raise UVMDataValidationError(
                        "Normalized input image normalization does not match bundle "
                        "preprocessing_config normalization."
                    )
                if batch.tensor.dtype != expected_dtype:
                    batch = VisionImageBatch(
                        tensor=batch.tensor.to(dtype=expected_dtype),
                        channel_semantics=batch.channel_semantics,
                        range_policy=batch.range_policy,
                        layout=batch.layout,
                        normalization=batch.normalization,
                    )
            else:
                if batch.range_policy != input_spec.normalization.source_range:
                    batch = batch.to_float_0_1(dtype=expected_dtype)
                batch = batch.normalize(input_spec.normalization, dtype=expected_dtype)
        elif batch.range_policy != input_spec.range_policy:
            if input_spec.range_policy == PixelRangePolicy.FLOAT_0_1:
                batch = batch.to_float_0_1(dtype=expected_dtype)
            else:
                raise UVMDataValidationError(
                    f"Input range_policy {batch.range_policy.value!r} mismatches bundle "
                    f"expected range_policy {input_spec.range_policy.value!r}."
                )
    elif batch.tensor.dtype != expected_dtype:
        if batch.range_policy == PixelRangePolicy.UINT8_0_255:
            batch = batch.to_float_0_1(dtype=expected_dtype)
        else:
            batch = VisionImageBatch(
                tensor=batch.tensor.to(dtype=expected_dtype),
                channel_semantics=batch.channel_semantics,
                range_policy=batch.range_policy,
                layout=batch.layout,
                normalization=batch.normalization,
            )

    tensor = batch.tensor
    if tensor.dtype != expected_dtype:
        tensor = tensor.to(dtype=expected_dtype)
    assert_finite(tensor, name="inference_input")

    n, _, h_orig, w_orig = tensor.shape
    original_sizes = tuple((h_orig, w_orig) for _ in range(n))

    sy, sx = 1.0, 1.0
    if target_size_hw is not None and (h_orig, w_orig) != target_size_hw:
        h_dst, w_dst = target_size_hw
        tensor = _resize_nchw_bilinear(tensor, target_hw=(h_dst, w_dst))
        sy = float(h_dst) / float(h_orig)
        sx = float(w_dst) / float(w_orig)

    _, _, h_cur, w_cur = tensor.shape
    h_pad, w_pad = h_cur, w_cur
    if input_spec is not None and input_spec.size_divisibility is not None:
        div = input_spec.size_divisibility
        h_pad = int(math.ceil(h_cur / div) * div)
        w_pad = int(math.ceil(w_cur / div) * div)
    if (h_pad, w_pad) != (h_cur, w_cur):
        padded = tensor.new_zeros((n, tensor.shape[1], h_pad, w_pad))
        padded[:, :, :h_cur, :w_cur] = tensor
        tensor = padded

    if input_spec is not None:
        if input_spec.expected_height is not None and h_pad != input_spec.expected_height:
            raise UVMShapeError(
                f"Input height {h_pad} mismatches expected_height={input_spec.expected_height}."
            )
        if input_spec.expected_width is not None and w_pad != input_spec.expected_width:
            raise UVMShapeError(
                f"Input width {w_pad} mismatches expected_width={input_spec.expected_width}."
            )

    tensor = tensor.to(device=target_device)
    valid_regions = tuple((0, 0, w_cur, h_cur) for _ in range(n))
    scales = tuple((sy, sx) for _ in range(n))
    return PreprocessedInferenceBatch(
        tensor=tensor,
        original_sizes_hw=original_sizes,
        valid_regions=valid_regions,
        scale_factors_yx=scales,
    )


__all__ = [
    "PreprocessedInferenceBatch",
    "prepare_inference_inputs",
]
