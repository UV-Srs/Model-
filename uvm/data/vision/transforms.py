"""Deterministic EXIF, resize, letterbox, and VisionInputSpec sample transforms.

Purpose:
    Apply fail-loud EXIF coordinate transforms, optional Pillow-based spatial
    resizing/letterboxing, range scaling, normalization, and layout formatting so
    images and bounding boxes remain geometrically synchronized without importing
    ``torch.nn``.

Dependencies:
    ``collections.abc``, ``typing``, ``numpy``, ``torch``, optional ``Pillow``,
    ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.io``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.data.vision.io import DecodedImageRecord
from uvm.vision.adapters import SegmentationMask
from uvm.vision.annotations import BoundingBoxes, DetectionAnnotation
from uvm.vision.core import (
    SUPPORTED_FLOAT_DTYPES,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
    resolve_metadata_arg,
    validate_image_size,
)
from uvm.vision.inputs import VisionImage

ResizeMode = Literal["none", "direct", "letterbox"]
LetterboxAlignment = Literal["center", "top_left"]
InterpolationMode = Literal["bilinear", "nearest", "bicubic"]
EXIFAnnotationSpace = Literal["raw_pixels", "display_oriented"]

_ORIENTATION_SWAPS_HW: frozenset[int] = frozenset({5, 6, 7, 8})


def transform_boxes_for_exif(
    boxes_xyxy: torch.Tensor,
    *,
    raw_size: tuple[int, int],
    orientation: int,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Transform canonical ``(M, 4)`` XYXY absolute boxes for EXIF orientation ``1..8``."""
    if not isinstance(boxes_xyxy, torch.Tensor) or boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        raise UVMConfigError("boxes_xyxy must be a (M, 4) torch.Tensor.")
    if (
        isinstance(orientation, bool)
        or not isinstance(orientation, int)
        or not (1 <= orientation <= 8)
    ):
        raise UVMDataValidationError(
            f"EXIF orientation must be an int in 1..8, got {orientation!r}."
        )
    h_raw, w_raw = validate_image_size(raw_size)
    post_size = (w_raw, h_raw) if orientation in _ORIENTATION_SWAPS_HW else (h_raw, w_raw)
    if boxes_xyxy.shape[0] == 0 or orientation == 1:
        return boxes_xyxy.clone(), post_size

    orig_dtype = boxes_xyxy.dtype
    work = boxes_xyxy if orig_dtype == torch.float64 else boxes_xyxy.to(torch.float64)
    x1, y1, x2, y2 = work.unbind(dim=-1)
    w_f = float(w_raw)
    h_f = float(h_raw)

    if orientation == 2:
        out = torch.stack((w_f - x2, y1, w_f - x1, y2), dim=-1)
    elif orientation == 3:
        out = torch.stack((w_f - x2, h_f - y2, w_f - x1, h_f - y1), dim=-1)
    elif orientation == 4:
        out = torch.stack((x1, h_f - y2, x2, h_f - y1), dim=-1)
    elif orientation == 5:
        out = torch.stack((y1, x1, y2, x2), dim=-1)
    elif orientation == 6:
        out = torch.stack((h_f - y2, x1, h_f - y1, x2), dim=-1)
    elif orientation == 7:
        out = torch.stack((h_f - y2, w_f - x2, h_f - y1, w_f - x1), dim=-1)
    else:  # orientation == 8
        out = torch.stack((y1, w_f - x2, y2, w_f - x1), dim=-1)

    restored = out if orig_dtype == torch.float64 else out.to(orig_dtype)
    return restored, post_size


def transform_mask_for_exif(
    mask_hw: torch.Tensor,
    *,
    orientation: int,
) -> torch.Tensor:
    """Transform a 2D ``(H, W)`` integer mask for EXIF orientation ``1..8``."""
    if not isinstance(mask_hw, torch.Tensor) or mask_hw.ndim != 2:
        raise UVMConfigError("mask_hw must be a 2D (H, W) torch.Tensor.")
    if (
        isinstance(orientation, bool)
        or not isinstance(orientation, int)
        or not (1 <= orientation <= 8)
    ):
        raise UVMDataValidationError(
            f"EXIF orientation must be an int in 1..8, got {orientation!r}."
        )
    if orientation == 1:
        return mask_hw.clone()
    if orientation == 2:
        return mask_hw.flip(1).contiguous()
    if orientation == 3:
        return torch.rot90(mask_hw, 2, dims=(0, 1)).contiguous()
    if orientation == 4:
        return mask_hw.flip(0).contiguous()
    if orientation == 5:
        return mask_hw.t().contiguous()
    if orientation == 6:
        return torch.rot90(mask_hw, -1, dims=(0, 1)).contiguous()
    if orientation == 7:
        return mask_hw.t().flip(0).flip(1).contiguous()
    # orientation == 8
    return torch.rot90(mask_hw, 1, dims=(0, 1)).contiguous()


def _resize_mask_hw_nearest(
    mask_hw: torch.Tensor,
    *,
    target_hw: tuple[int, int],
) -> torch.Tensor:
    """Resize a 2D ``(H, W)`` integer mask strictly via nearest-neighbor interpolation."""
    h_t, w_t = target_hw
    h_s, w_s = int(mask_hw.shape[0]), int(mask_hw.shape[1])
    if (h_s, w_s) == (h_t, w_t):
        return mask_hw.clone()
    y_idx = torch.clamp(
        ((torch.arange(h_t, dtype=torch.float64) + 0.5) * (h_s / h_t)).floor().long(),
        0,
        h_s - 1,
    )
    x_idx = torch.clamp(
        ((torch.arange(w_t, dtype=torch.float64) + 0.5) * (w_s / w_t)).floor().long(),
        0,
        w_s - 1,
    )
    return mask_hw[y_idx, :][:, x_idx].contiguous()


def _resize_hwc_uint8_pillow(
    tensor_hwc: torch.Tensor,
    *,
    target_hw: tuple[int, int],
    interpolation: InterpolationMode,
) -> torch.Tensor:
    try:
        from PIL import Image
    except ImportError as exc:
        raise UVMConfigError(
            "Pillow is required for vision image resizing; install 'uvm[data]' (Pillow==12.3.0)."
        ) from exc

    resample_map = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
    }
    if interpolation not in resample_map:
        raise UVMConfigError(f"Unsupported interpolation {interpolation!r}.")

    h_t, w_t = target_hw
    h_src, w_src, c = int(tensor_hwc.shape[0]), int(tensor_hwc.shape[1]), int(tensor_hwc.shape[2])
    if (h_src, w_src) == (h_t, w_t):
        return tensor_hwc

    arr = tensor_hwc.detach().cpu().numpy()
    if c == 1:
        pil_src = Image.fromarray(arr[:, :, 0], mode="L")
        pil_dst = pil_src.resize((w_t, h_t), resample=resample_map[interpolation])
        out_arr = np.array(pil_dst, dtype=np.uint8, copy=True)[:, :, np.newaxis]
    elif c == 3:
        pil_src = Image.fromarray(arr, mode="RGB")
        pil_dst = pil_src.resize((w_t, h_t), resample=resample_map[interpolation])
        out_arr = np.array(pil_dst, dtype=np.uint8, copy=True)
    elif c == 4:
        pil_src = Image.fromarray(arr, mode="RGBA")
        pil_dst = pil_src.resize((w_t, h_t), resample=resample_map[interpolation])
        out_arr = np.array(pil_dst, dtype=np.uint8, copy=True)
    else:
        raise UVMConfigError(
            f"Pillow spatial resizing requires 1, 3, or 4 channels, got {c}."
        )
    return torch.from_numpy(np.ascontiguousarray(out_arr).copy())


def _convert_hwc_uint8_to_source_policy(
    tensor_hwc_uint8: torch.Tensor,
    *,
    channel_semantics: ChannelSemantics,
    target_policy: PixelRangePolicy,
    normalization_source_range: PixelRangePolicy | None,
    float_dtype: torch.dtype,
    metadata: Mapping[str, Any] | None,
) -> VisionImage:
    resolved_meta = resolve_metadata_arg(metadata)
    base = VisionImage(
        tensor=tensor_hwc_uint8,
        channel_semantics=channel_semantics,
        range_policy=PixelRangePolicy.UINT8_0_255,
        layout=ImageLayout.HWC,
        metadata=resolved_meta,
    )
    eff_policy = (
        normalization_source_range
        if target_policy == PixelRangePolicy.NORMALIZED_FLOAT
        else target_policy
    )
    assert eff_policy is not None
    if eff_policy == PixelRangePolicy.UINT8_0_255:
        return base
    if eff_policy == PixelRangePolicy.FLOAT_0_1:
        return base.to_float_0_1(dtype=float_dtype)
    if eff_policy == PixelRangePolicy.FLOAT_0_255:
        return VisionImage(
            tensor=tensor_hwc_uint8.to(dtype=float_dtype),
            channel_semantics=channel_semantics,
            range_policy=PixelRangePolicy.FLOAT_0_255,
            layout=ImageLayout.HWC,
            metadata=resolved_meta,
        )
    if eff_policy == PixelRangePolicy.FLOAT_MINUS_1_1:
        scaled = tensor_hwc_uint8.to(dtype=float_dtype) / 127.5 - 1.0
        scaled = scaled.clamp(min=-1.0, max=1.0)
        return VisionImage(
            tensor=scaled,
            channel_semantics=channel_semantics,
            range_policy=PixelRangePolicy.FLOAT_MINUS_1_1,
            layout=ImageLayout.HWC,
            metadata=resolved_meta,
        )
    raise UVMConfigError(f"Unsupported pixel range policy {eff_policy.value!r}.")


def _letterbox_pad_vision_image(
    image: VisionImage,
    *,
    target_size: tuple[int, int],
    alignment: LetterboxAlignment,
    pad_value: float,
) -> tuple[VisionImage, tuple[int, int, int, int]]:
    h_t, w_t = target_size
    h_s, w_s = image.spatial_size
    if alignment == "top_left":
        pad_top = 0
        pad_left = 0
    else:
        pad_top = (h_t - h_s) // 2
        pad_left = (w_t - w_s) // 2

    if image.range_policy == PixelRangePolicy.UINT8_0_255:
        fill_scalar: int | float = int(round(pad_value))
    else:
        fill_scalar = float(pad_value)

    canvas = torch.full(
        (h_t, w_t, image.channels),
        fill_scalar,
        dtype=image.dtype,
        device=image.device,
    )
    canvas[pad_top : pad_top + h_s, pad_left : pad_left + w_s, :] = image.tensor
    padded = VisionImage(
        tensor=canvas,
        channel_semantics=image.channel_semantics,
        range_policy=image.range_policy,
        layout=ImageLayout.HWC,
        metadata=image.metadata,
    )
    valid_region = (pad_left, pad_top, pad_left + w_s, pad_top + h_s)
    return padded, valid_region


def _scale_and_shift_boxes(
    boxes_xyxy: torch.Tensor,
    *,
    scale_x: float,
    scale_y: float,
    shift_x: int,
    shift_y: int,
    target_size: tuple[int, int],
    box_tolerance: float,
) -> BoundingBoxes:
    if boxes_xyxy.shape[0] == 0:
        return BoundingBoxes.empty(
            image_size=target_size,
            coordinate_system=CoordinateSystem.ABSOLUTE,
            dtype=boxes_xyxy.dtype,
            device=boxes_xyxy.device,
        )
    work = boxes_xyxy.to(dtype=torch.float64)
    scale_t = torch.tensor(
        [scale_x, scale_y, scale_x, scale_y], dtype=torch.float64, device=boxes_xyxy.device
    )
    shift_t = torch.tensor(
        [float(shift_x), float(shift_y), float(shift_x), float(shift_y)],
        dtype=torch.float64,
        device=boxes_xyxy.device,
    )
    transformed = work * scale_t + shift_t
    out = transformed if boxes_xyxy.dtype == torch.float64 else transformed.to(boxes_xyxy.dtype)
    # Account for scale tolerance proportional to coordinate scaling
    scale_max = max(scale_x, scale_y, 1.0)
    eff_tol = max(box_tolerance * scale_max, 1e-4 if boxes_xyxy.dtype == torch.float32 else 0.0)
    return BoundingBoxes(
        boxes=out,
        image_size=target_size,
        coordinate_system=CoordinateSystem.ABSOLUTE,
        box_format=BoxFormat.XYXY,
        tolerance=eff_tol,
    )


def apply_sample_pipeline(
    decoded: DecodedImageRecord,
    *,
    input_spec: VisionInputSpec,
    apply_exif_transpose: bool,
    exif_annotation_space: EXIFAnnotationSpace,
    resize_mode: ResizeMode,
    target_size: tuple[int, int] | None,
    letterbox_alignment: LetterboxAlignment,
    interpolation: InterpolationMode,
    pad_value: float,
    float_dtype: torch.dtype = torch.float32,
    sample_metadata: Mapping[str, Any] | None = None,
    recorded_size: tuple[int, int] | None = None,
    raw_boxes: torch.Tensor | None = None,
    raw_labels: torch.Tensor | None = None,
    box_format: BoxFormat = BoxFormat.XYXY,
    coordinate_system: CoordinateSystem = CoordinateSystem.ABSOLUTE,
    image_id: str | int | None = None,
    num_classes: int | None = None,
    annotation_metadata: Mapping[str, Any] | None = None,
    box_tolerance: float = 0.0,
) -> tuple[VisionImage, DetectionAnnotation | None, tuple[int, int, int, int]]:
    """Run EXIF alignment, optional resizing/letterbox, range conversion, and layout formatting."""
    if float_dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMConfigError(f"Unsupported float_dtype {float_dtype}.")

    active_size = (
        decoded.post_size
        if (apply_exif_transpose and exif_annotation_space == "display_oriented")
        else decoded.raw_size
    )
    if recorded_size is not None and recorded_size != active_size:
        raise UVMDataValidationError(
            f"Recorded annotation size {recorded_size} mismatches image size {active_size} "
            f"(exif_orientation={decoded.exif_orientation}, "
            f"exif_annotation_space={exif_annotation_space!r})."
        )

    annotation: DetectionAnnotation | None = None
    if raw_boxes is not None:
        if raw_labels is None:
            raise UVMConfigError("raw_labels is required when raw_boxes is provided.")
        annotation = DetectionAnnotation.from_tensors(
            raw_boxes,
            raw_labels,
            image_size=active_size,
            box_format=box_format,
            coordinate_system=coordinate_system,
            image_id=image_id,
            num_classes=num_classes,
            metadata=annotation_metadata,
            tolerance=box_tolerance,
        )
        if decoded.did_transpose and exif_annotation_space == "raw_pixels":
            transformed_boxes, post_hw = transform_boxes_for_exif(
                annotation.boxes.boxes,
                raw_size=decoded.raw_size,
                orientation=decoded.exif_orientation,
            )
            if post_hw != decoded.post_size:
                raise UVMDataValidationError(
                    f"EXIF box geometry size {post_hw} mismatches decoded post_size "
                    f"{decoded.post_size}."
                )
            annotation = DetectionAnnotation(
                boxes=BoundingBoxes(
                    boxes=transformed_boxes,
                    image_size=post_hw,
                    coordinate_system=CoordinateSystem.ABSOLUTE,
                    box_format=BoxFormat.XYXY,
                    tolerance=annotation.boxes.tolerance,
                ),
                labels=annotation.labels,
                image_id=annotation.image_id,
                num_classes=annotation.num_classes,
                metadata=annotation.metadata,
            )

    h_post, w_post = decoded.post_size
    img_hwc = decoded.tensor_hwc_uint8
    valid_region: tuple[int, int, int, int] = (0, 0, w_post, h_post)

    if resize_mode == "none":
        norm_src = (
            input_spec.normalization.source_range
            if input_spec.normalization is not None
            else None
        )
        vision_img = _convert_hwc_uint8_to_source_policy(
            img_hwc,
            channel_semantics=input_spec.channel_semantics,
            target_policy=input_spec.range_policy,
            normalization_source_range=norm_src,
            float_dtype=float_dtype,
            metadata=sample_metadata,
        )
    elif resize_mode == "direct":
        if target_size is None:
            raise UVMConfigError("target_size is required when resize_mode='direct'.")
        h_t, w_t = target_size
        resized_hwc = _resize_hwc_uint8_pillow(
            img_hwc, target_hw=(h_t, w_t), interpolation=interpolation
        )
        norm_src = (
            input_spec.normalization.source_range
            if input_spec.normalization is not None
            else None
        )
        vision_img = _convert_hwc_uint8_to_source_policy(
            resized_hwc,
            channel_semantics=input_spec.channel_semantics,
            target_policy=input_spec.range_policy,
            normalization_source_range=norm_src,
            float_dtype=float_dtype,
            metadata=sample_metadata,
        )
        valid_region = (0, 0, w_t, h_t)
        if annotation is not None:
            scaled_bb = _scale_and_shift_boxes(
                annotation.boxes.boxes,
                scale_x=float(w_t) / float(w_post),
                scale_y=float(h_t) / float(h_post),
                shift_x=0,
                shift_y=0,
                target_size=(h_t, w_t),
                box_tolerance=box_tolerance,
            )
            annotation = DetectionAnnotation(
                boxes=scaled_bb,
                labels=annotation.labels,
                image_id=annotation.image_id,
                num_classes=annotation.num_classes,
                metadata=annotation.metadata,
            )
    elif resize_mode == "letterbox":
        if target_size is None:
            raise UVMConfigError("target_size is required when resize_mode='letterbox'.")
        h_t, w_t = target_size
        scale = min(float(h_t) / float(h_post), float(w_t) / float(w_post))
        h_s = min(h_t, max(1, int(math.floor(float(h_post) * scale + 0.5))))
        w_s = min(w_t, max(1, int(math.floor(float(w_post) * scale + 0.5))))
        resized_hwc = _resize_hwc_uint8_pillow(
            img_hwc, target_hw=(h_s, w_s), interpolation=interpolation
        )
        norm_src = (
            input_spec.normalization.source_range
            if input_spec.normalization is not None
            else None
        )
        src_img = _convert_hwc_uint8_to_source_policy(
            resized_hwc,
            channel_semantics=input_spec.channel_semantics,
            target_policy=input_spec.range_policy,
            normalization_source_range=norm_src,
            float_dtype=float_dtype,
            metadata=sample_metadata,
        )
        vision_img, valid_region = _letterbox_pad_vision_image(
            src_img,
            target_size=(h_t, w_t),
            alignment=letterbox_alignment,
            pad_value=pad_value,
        )
        if annotation is not None:
            vx0, vy0, _, _ = valid_region
            scaled_bb = _scale_and_shift_boxes(
                annotation.boxes.boxes,
                scale_x=float(w_s) / float(w_post),
                scale_y=float(h_s) / float(h_post),
                shift_x=vx0,
                shift_y=vy0,
                target_size=(h_t, w_t),
                box_tolerance=box_tolerance,
            )
            annotation = DetectionAnnotation(
                boxes=scaled_bb,
                labels=annotation.labels,
                image_id=annotation.image_id,
                num_classes=annotation.num_classes,
                metadata=annotation.metadata,
            )
    else:
        raise UVMConfigError(f"Unsupported resize_mode {resize_mode!r}.")

    if input_spec.range_policy == PixelRangePolicy.NORMALIZED_FLOAT:
        assert input_spec.normalization is not None
        vision_img = vision_img.normalize(input_spec.normalization, dtype=float_dtype)

    if input_spec.layout == ImageLayout.NCHW:
        vision_img = vision_img.to_chw()
    else:
        vision_img = vision_img.to_hwc()

    return vision_img, annotation, valid_region


def apply_segmentation_mask_pipeline(
    mask_hw: torch.Tensor,
    *,
    decoded: DecodedImageRecord,
    num_classes: int,
    ignore_index: int,
    apply_exif_transpose: bool,
    exif_annotation_space: EXIFAnnotationSpace,
    resize_mode: ResizeMode,
    target_size: tuple[int, int] | None,
    letterbox_alignment: LetterboxAlignment,
    valid_region: tuple[int, int, int, int],
    canvas_size_hw: tuple[int, int],
) -> SegmentationMask:
    """Align, nearest-neighbor resize/letterbox, and validate a segmentation mask."""
    active_size = (
        decoded.post_size
        if (apply_exif_transpose and exif_annotation_space == "display_oriented")
        else decoded.raw_size
    )
    if (int(mask_hw.shape[0]), int(mask_hw.shape[1])) != active_size:
        raise UVMDataValidationError(
            f"Segmentation mask size {(int(mask_hw.shape[0]), int(mask_hw.shape[1]))} "
            f"mismatches active image size {active_size}."
        )
    # Validate pixel values before spatial ops
    _ = SegmentationMask(tensor=mask_hw, num_classes=num_classes, ignore_index=ignore_index)

    work = mask_hw
    if decoded.did_transpose and exif_annotation_space == "raw_pixels":
        work = transform_mask_for_exif(work, orientation=decoded.exif_orientation)
        if (int(work.shape[0]), int(work.shape[1])) != decoded.post_size:
            raise UVMDataValidationError(
                f"EXIF mask size {(int(work.shape[0]), int(work.shape[1]))} mismatches "
                f"decoded post_size {decoded.post_size}."
            )

    if resize_mode == "none":
        return SegmentationMask(tensor=work, num_classes=num_classes, ignore_index=ignore_index)
    if resize_mode == "direct":
        if target_size is None:
            raise UVMConfigError("target_size is required when resize_mode='direct'.")
        resized = _resize_mask_hw_nearest(work, target_hw=target_size)
        return SegmentationMask(tensor=resized, num_classes=num_classes, ignore_index=ignore_index)
    if resize_mode == "letterbox":
        vx0, vy0, vx1, vy1 = valid_region
        h_s, w_s = vy1 - vy0, vx1 - vx0
        h_c, w_c = canvas_size_hw
        resized = _resize_mask_hw_nearest(work, target_hw=(h_s, w_s))
        canvas = torch.full((h_c, w_c), ignore_index, dtype=torch.int64, device=work.device)
        canvas[vy0:vy1, vx0:vx1] = resized
        return SegmentationMask(tensor=canvas, num_classes=num_classes, ignore_index=ignore_index)
    raise UVMConfigError(f"Unsupported resize_mode {resize_mode!r}.")


__all__ = [
    "EXIFAnnotationSpace",
    "InterpolationMode",
    "LetterboxAlignment",
    "ResizeMode",
    "apply_sample_pipeline",
    "apply_segmentation_mask_pipeline",
    "transform_boxes_for_exif",
    "transform_mask_for_exif",
]
