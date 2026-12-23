"""Deterministic, task-aware Vision augmentation pipeline and worker epoch propagation.

Purpose:
    Provide reproducible geometric and photometric augmentations operating on
    canonical ``VisionImage``, ``AdaptedClassificationSample``, and
    ``AdaptedDetectionSample`` contracts using isolated per-(seed, epoch, sample_id)
    ``torch.Generator`` instances, with explicit ``(index, epoch)`` propagation
    for Windows ``spawn`` and ``persistent_workers=True`` DataLoaders.

Public Interfaces:
    - ``VisionSampleT``
    - ``VisionAugmentationOp``
    - ``RandomHorizontalFlip``
    - ``RandomVerticalFlip``
    - ``RandomRotate90``
    - ``Resize``
    - ``RandomResizedCrop``
    - ``RandomBrightness``
    - ``RandomContrast``
    - ``RandomSaturation``
    - ``RandomGrayscale``
    - ``VisionAugmentationPipeline``
    - ``EpochAwareSampler``
    - ``AugmentedVisionDataset``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``math``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.data.transforms``, ``uvm.data.vision.*``, ``uvm.vision.*``.
    Never imports ``torch.nn``, ``uvm.tasks``, ``uvm.training``, or ``uvm.architectures``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, cast, runtime_checkable

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.sampling import DeterministicEpochSampler
from uvm.core.schema import validate_finite_float, validate_non_negative_int, validate_positive_int
from uvm.data.transforms import create_sample_generator
from uvm.data.vision.contracts import BaseVisionDataset
from uvm.data.vision.splits import VisionDatasetSplitSubset
from uvm.data.vision.validation import attach_detection_flags_metadata, extract_detection_flags
from uvm.vision.adapters import (
    AdaptedClassificationSample,
    AdaptedCountingSample,
    AdaptedDetectionSample,
    AdaptedRegressionSample,
    AdaptedSegmentationSample,
    SegmentationMask,
)
from uvm.vision.annotations import (
    BoundingBoxes,
    DetectionAnnotation,
    convert_box_format,
    denormalize_boxes,
    normalize_boxes,
)
from uvm.vision.core import (
    UNNORMALIZED_FLOAT_BOUNDS,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    ImageLayout,
    PixelRangePolicy,
    validate_image_size,
)
from uvm.vision.inputs import VisionImage

VisionSample = (
    VisionImage
    | AdaptedClassificationSample
    | AdaptedDetectionSample
    | AdaptedSegmentationSample
    | AdaptedRegressionSample
    | AdaptedCountingSample
)
VisionSampleT = TypeVar("VisionSampleT", bound=VisionSample)


def _validate_probability(p: Any, name: str = "p") -> float:
    val = validate_finite_float(p, name)
    if val < 0.0 or val > 1.0:
        raise UVMConfigError(f"{name} must be in [0.0, 1.0], got {val}.")
    return val


def _validate_factor_range(
    value: float | tuple[float, float],
    *,
    name: str,
    min_allowed: float = 0.0,
) -> tuple[float, float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        delta = validate_finite_float(value, name)
        if delta < 0.0:
            raise UVMConfigError(f"{name} delta must be >= 0.0, got {delta}.")
        low = max(min_allowed, 1.0 - delta)
        high = 1.0 + delta
        return (low, high)
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
    ):
        low = validate_finite_float(value[0], f"{name}[0]")
        high = validate_finite_float(value[1], f"{name}[1]")
        if low < min_allowed or low > high:
            raise UVMConfigError(
                f"{name} bounds must satisfy {min_allowed} <= low <= high, got {(low, high)}."
            )
        return (low, high)
    raise UVMConfigError(
        f"{name} must be a non-negative float or (low, high) tuple, got {value!r}."
    )


def _bernoulli(generator: torch.Generator, p: float) -> bool:
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    return float(torch.rand((), generator=generator, device="cpu").item()) < p


def _uniform(generator: torch.Generator, low: float, high: float) -> float:
    if low == high:
        return low
    u = float(torch.rand((), generator=generator, device="cpu").item())
    return low + (high - low) * u


def _to_chw_tensor(image: VisionImage) -> tuple[torch.Tensor, ImageLayout]:
    if not isinstance(image, VisionImage):
        raise UVMConfigError(f"Expected VisionImage, got {type(image).__name__}.")
    image.validate()
    if image.layout == ImageLayout.CHW:
        return image.tensor, ImageLayout.CHW
    return image.to_chw().tensor, ImageLayout.HWC


def _wrap_chw_tensor(
    chw_tensor: torch.Tensor,
    *,
    template: VisionImage,
    target_layout: ImageLayout,
    channel_semantics: ChannelSemantics | None = None,
    metadata_override: Mapping[str, Any] | None = None,
) -> VisionImage:
    meta = dict(template.metadata) if metadata_override is None else dict(metadata_override)
    if "valid_region" in meta:
        h_new, w_new = int(chw_tensor.shape[1]), int(chw_tensor.shape[2])
        meta["valid_region"] = [0, 0, w_new, h_new]
    out = VisionImage(
        tensor=chw_tensor,
        channel_semantics=channel_semantics or template.channel_semantics,
        range_policy=template.range_policy,
        layout=ImageLayout.CHW,
        normalization=template.normalization,
        metadata=meta,
    )
    return out if target_layout == ImageLayout.CHW else out.to_hwc()


def _resize_chw_tensor(
    chw: torch.Tensor,
    *,
    target_hw: tuple[int, int],
    mode: str,
) -> torch.Tensor:
    """Resize a ``(C, H, W)`` tensor purely in PyTorch without importing ``torch.nn``."""
    h_dst, w_dst = target_hw
    _, h_src, w_src = chw.shape
    if (h_src, w_src) == (h_dst, w_dst):
        return chw.clone()

    orig_dtype = chw.dtype
    dev = chw.device
    if mode == "nearest":
        y_idx = (torch.arange(h_dst, device=dev, dtype=torch.float64) + 0.5) * (h_src / h_dst)
        x_idx = (torch.arange(w_dst, device=dev, dtype=torch.float64) + 0.5) * (w_src / w_dst)
        ys = torch.clamp(y_idx.floor().long(), 0, h_src - 1)
        xs = torch.clamp(x_idx.floor().long(), 0, w_src - 1)
        return chw[:, ys][:, :, xs].contiguous()

    # Bilinear interpolation (align_corners=False semantics)
    low_prec = (torch.uint8, torch.float16, torch.bfloat16)
    work = chw.to(dtype=torch.float32) if orig_dtype in low_prec else chw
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
    wy = (fy - y0.to(work.dtype)).view(1, h_dst, 1)
    wx = (fx - x0.to(work.dtype)).view(1, 1, w_dst)

    v00 = work[:, y0][:, :, x0]
    v01 = work[:, y0][:, :, x1]
    v10 = work[:, y1][:, :, x0]
    v11 = work[:, y1][:, :, x1]
    out = (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    )
    if orig_dtype == torch.uint8:
        return out.round().clamp(0.0, 255.0).to(dtype=torch.uint8).contiguous()
    if out.dtype != orig_dtype:
        return out.to(dtype=orig_dtype).contiguous()
    return out.contiguous()


def _extract_sample_parts(
    sample: VisionSample,
) -> tuple[VisionImage, AdaptedSegmentationSample | None, AdaptedDetectionSample | None]:
    if isinstance(sample, VisionImage):
        sample.validate()
        return sample, None, None
    if isinstance(sample, AdaptedClassificationSample):
        return sample.image, None, None
    if isinstance(sample, AdaptedDetectionSample):
        return sample.image, None, sample
    if isinstance(sample, AdaptedSegmentationSample):
        return sample.image, sample, None
    if isinstance(sample, (AdaptedRegressionSample, AdaptedCountingSample)):
        return sample.image, None, None
    raise UVMConfigError(
        "Augmentation sample must be VisionImage, AdaptedClassificationSample, "
        "AdaptedDetectionSample, AdaptedSegmentationSample, AdaptedRegressionSample, or "
        f"AdaptedCountingSample, got {type(sample).__name__}."
    )


def _wrap_mask_hw(mask_hw: torch.Tensor, *, template: SegmentationMask) -> SegmentationMask:
    return SegmentationMask(
        tensor=mask_hw.contiguous(),
        num_classes=template.num_classes,
        ignore_index=template.ignore_index,
    )


def _rebuild_sample(
    sample: VisionSampleT,
    *,
    image: VisionImage,
    annotation: DetectionAnnotation | None = None,
    mask: SegmentationMask | None = None,
) -> VisionSampleT:
    rebuilt: VisionSample
    if isinstance(sample, VisionImage):
        rebuilt = image
    elif isinstance(sample, AdaptedClassificationSample):
        rebuilt = AdaptedClassificationSample(image=image, label=sample.label)
    elif isinstance(sample, AdaptedSegmentationSample):
        new_mask = mask if mask is not None else sample.mask
        rebuilt = AdaptedSegmentationSample(image=image, mask=new_mask)
    elif isinstance(sample, AdaptedRegressionSample):
        rebuilt = AdaptedRegressionSample(
            image=image, targets=sample.targets, valid_mask=sample.valid_mask
        )
    elif isinstance(sample, AdaptedCountingSample):
        rebuilt = AdaptedCountingSample(image=image, count=sample.count)
    else:
        assert isinstance(sample, AdaptedDetectionSample)
        ann = annotation if annotation is not None else sample.annotation
        rebuilt = AdaptedDetectionSample(image=image, annotation=ann)
    return cast(VisionSampleT, rebuilt)


def _ann_to_xyxy_abs(ann: DetectionAnnotation) -> torch.Tensor:
    b = ann.boxes.boxes
    if b.shape[0] == 0:
        return b.clone()
    t = b.to(torch.float64) if b.dtype != torch.float64 else b.clone()
    if ann.boxes.coordinate_system == CoordinateSystem.NORMALIZED:
        t = denormalize_boxes(t, image_size=ann.image_size, box_format=ann.boxes.box_format)
    if ann.boxes.box_format != BoxFormat.XYXY:
        t = convert_box_format(t, src_format=ann.boxes.box_format, dst_format=BoxFormat.XYXY)
    return t


def _xyxy_abs_to_annotation(
    xyxy_abs: torch.Tensor,
    *,
    keep_mask: torch.Tensor | None,
    new_size_hw: tuple[int, int],
    template: DetectionAnnotation,
) -> DetectionAnnotation:
    orig_dtype = template.boxes.boxes.dtype
    if keep_mask is not None:
        xyxy_abs = xyxy_abs[keep_mask]
        labels = template.labels[keep_mask]
        old_diff, old_crowd = extract_detection_flags(template)
        keep_list = [bool(v) for v in keep_mask.tolist()]
        new_diff = [bool(d) for d, k in zip(old_diff.tolist(), keep_list, strict=True) if k]
        new_crowd = [bool(c) for c, k in zip(old_crowd.tolist(), keep_list, strict=True) if k]
        base_meta = {
            k: v for k, v in template.metadata.items() if k not in {"is_difficult", "is_crowd"}
        }
        new_meta = attach_detection_flags_metadata(
            base_meta,
            num_objects=int(labels.shape[0]),
            is_difficult=new_diff,
            is_crowd=new_crowd,
        )
    else:
        labels = template.labels
        new_meta = dict(template.metadata)

    if xyxy_abs.shape[0] == 0:
        out_boxes_t = torch.zeros((0, 4), dtype=orig_dtype, device=xyxy_abs.device)
    else:
        out_t = xyxy_abs
        if template.boxes.box_format != BoxFormat.XYXY:
            out_t = convert_box_format(
                out_t, src_format=BoxFormat.XYXY, dst_format=template.boxes.box_format
            )
        if template.boxes.coordinate_system == CoordinateSystem.NORMALIZED:
            out_t = normalize_boxes(
                out_t, image_size=new_size_hw, box_format=template.boxes.box_format
            )
        out_boxes_t = out_t if out_t.dtype == orig_dtype else out_t.to(dtype=orig_dtype)

    return DetectionAnnotation(
        boxes=BoundingBoxes(
            boxes=out_boxes_t,
            box_format=template.boxes.box_format,
            coordinate_system=template.boxes.coordinate_system,
            image_size=new_size_hw,
        ),
        labels=labels,
        image_id=template.image_id,
        num_classes=template.num_classes,
        metadata=new_meta,
    )


@runtime_checkable
class VisionAugmentationOp(Protocol):
    """Protocol for deterministic Vision augmentation operations."""

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        """Apply augmentation to ``sample`` deterministically using ``generator``."""


@dataclass(frozen=True)
class RandomHorizontalFlip:
    """Deterministically flip image and detection boxes horizontally with probability ``p``."""

    p: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", _validate_probability(self.p, "RandomHorizontalFlip.p"))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, seg, det = _extract_sample_parts(sample)
        if not _bernoulli(generator, self.p):
            return sample
        chw, layout = _to_chw_tensor(img)
        _, h_val, w_val = chw.shape
        flipped = torch.flip(chw, dims=(-1,)).contiguous()
        new_img = _wrap_chw_tensor(flipped, template=img, target_layout=layout)
        if seg is not None:
            new_mask = _wrap_mask_hw(
                torch.flip(seg.mask.tensor, dims=(-1,)), template=seg.mask
            )
            return _rebuild_sample(sample, image=new_img, mask=new_mask)
        if det is None:
            return _rebuild_sample(sample, image=new_img)
        xyxy = _ann_to_xyxy_abs(det.annotation)
        if xyxy.shape[0] > 0:
            x1, y1, x2, y2 = xyxy.unbind(dim=-1)
            xyxy = torch.stack((float(w_val) - x2, y1, float(w_val) - x1, y2), dim=-1)
        new_ann = _xyxy_abs_to_annotation(
            xyxy, keep_mask=None, new_size_hw=(h_val, w_val), template=det.annotation
        )
        return _rebuild_sample(sample, image=new_img, annotation=new_ann)


@dataclass(frozen=True)
class RandomVerticalFlip:
    """Deterministically flip image and detection boxes vertically with probability ``p``."""

    p: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", _validate_probability(self.p, "RandomVerticalFlip.p"))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, seg, det = _extract_sample_parts(sample)
        if not _bernoulli(generator, self.p):
            return sample
        chw, layout = _to_chw_tensor(img)
        _, h_val, w_val = chw.shape
        flipped = torch.flip(chw, dims=(-2,)).contiguous()
        new_img = _wrap_chw_tensor(flipped, template=img, target_layout=layout)
        if seg is not None:
            new_mask = _wrap_mask_hw(
                torch.flip(seg.mask.tensor, dims=(-2,)), template=seg.mask
            )
            return _rebuild_sample(sample, image=new_img, mask=new_mask)
        if det is None:
            return _rebuild_sample(sample, image=new_img)
        xyxy = _ann_to_xyxy_abs(det.annotation)
        if xyxy.shape[0] > 0:
            x1, y1, x2, y2 = xyxy.unbind(dim=-1)
            xyxy = torch.stack((x1, float(h_val) - y2, x2, float(h_val) - y1), dim=-1)
        new_ann = _xyxy_abs_to_annotation(
            xyxy, keep_mask=None, new_size_hw=(h_val, w_val), template=det.annotation
        )
        return _rebuild_sample(sample, image=new_img, annotation=new_ann)


@dataclass(frozen=True)
class RandomRotate90:
    """Deterministically rotate image and boxes by a multiple of 90 degrees CCW."""

    p: float = 0.5
    k_choices: tuple[int, ...] = (1, 2, 3)

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", _validate_probability(self.p, "RandomRotate90.p"))
        if (
            isinstance(self.k_choices, (str, bytes))
            or not isinstance(self.k_choices, Sequence)
            or len(self.k_choices) == 0
        ):
            raise UVMConfigError("RandomRotate90.k_choices must be a non-empty sequence.")
        cleaned: list[int] = []
        for idx, k in enumerate(self.k_choices):
            if isinstance(k, bool) or not isinstance(k, int) or k not in (0, 1, 2, 3):
                raise UVMConfigError(
                    f"RandomRotate90.k_choices[{idx}] must be in {{0, 1, 2, 3}}, got {k!r}."
                )
            cleaned.append(k)
        object.__setattr__(self, "k_choices", tuple(cleaned))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, seg, det = _extract_sample_parts(sample)
        if not _bernoulli(generator, self.p):
            return sample
        choice_idx = int(
            torch.randint(0, len(self.k_choices), (1,), generator=generator, device="cpu").item()
        )
        k = self.k_choices[choice_idx]
        if k == 0:
            return sample
        chw, layout = _to_chw_tensor(img)
        _, h_val, w_val = chw.shape
        rotated = torch.rot90(chw, k=k, dims=(-2, -1)).contiguous()
        h_new, w_new = int(rotated.shape[1]), int(rotated.shape[2])
        new_img = _wrap_chw_tensor(rotated, template=img, target_layout=layout)
        if seg is not None:
            new_mask = _wrap_mask_hw(
                torch.rot90(seg.mask.tensor, k=k, dims=(-2, -1)), template=seg.mask
            )
            return _rebuild_sample(sample, image=new_img, mask=new_mask)
        if det is None:
            return _rebuild_sample(sample, image=new_img)

        xyxy = _ann_to_xyxy_abs(det.annotation)
        if xyxy.shape[0] > 0:
            x1, y1, x2, y2 = xyxy.unbind(dim=-1)
            wf, hf = float(w_val), float(h_val)
            if k == 1:
                xyxy = torch.stack((y1, wf - x2, y2, wf - x1), dim=-1)
            elif k == 2:
                xyxy = torch.stack((wf - x2, hf - y2, wf - x1, hf - y1), dim=-1)
            else:  # k == 3
                xyxy = torch.stack((hf - y2, x1, hf - y1, x2), dim=-1)
        new_ann = _xyxy_abs_to_annotation(
            xyxy, keep_mask=None, new_size_hw=(h_new, w_new), template=det.annotation
        )
        return _rebuild_sample(sample, image=new_img, annotation=new_ann)


@dataclass(frozen=True)
class Resize:
    """Deterministically resize image and detection bounding boxes to ``target_size``."""

    target_size: tuple[int, int]
    interpolation: str = "bilinear"

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_size", validate_image_size(self.target_size))
        if self.interpolation not in ("nearest", "bilinear"):
            raise UVMConfigError(
                f"Resize.interpolation must be 'nearest' or 'bilinear', got {self.interpolation!r}."
            )

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, seg, det = _extract_sample_parts(sample)
        chw, layout = _to_chw_tensor(img)
        _, h_src, w_src = chw.shape
        h_dst, w_dst = self.target_size
        resized = _resize_chw_tensor(chw, target_hw=(h_dst, w_dst), mode=self.interpolation)
        new_img = _wrap_chw_tensor(resized, template=img, target_layout=layout)
        if seg is not None:
            resized_mask = _resize_chw_tensor(
                seg.mask.tensor.unsqueeze(0), target_hw=(h_dst, w_dst), mode="nearest"
            ).squeeze(0)
            new_mask = _wrap_mask_hw(resized_mask, template=seg.mask)
            return _rebuild_sample(sample, image=new_img, mask=new_mask)
        if det is None:
            return _rebuild_sample(sample, image=new_img)
        xyxy = _ann_to_xyxy_abs(det.annotation)
        if xyxy.shape[0] > 0:
            sx = float(w_dst) / float(w_src)
            sy = float(h_dst) / float(h_src)
            x1, y1, x2, y2 = xyxy.unbind(dim=-1)
            xyxy = torch.stack((x1 * sx, y1 * sy, x2 * sx, y2 * sy), dim=-1)
        new_ann = _xyxy_abs_to_annotation(
            xyxy, keep_mask=None, new_size_hw=(h_dst, w_dst), template=det.annotation
        )
        return _rebuild_sample(sample, image=new_img, annotation=new_ann)


@dataclass(frozen=True)
class RandomResizedCrop:
    """Deterministically crop a random aspect-preserving region and resize to ``target_size``."""

    target_size: tuple[int, int]
    scale: tuple[float, float] = (0.5, 1.0)
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0)
    interpolation: str = "bilinear"
    min_box_size: float = 1.0
    min_visibility: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_size", validate_image_size(self.target_size))
        s0, s1 = _validate_factor_range(
            self.scale, name="RandomResizedCrop.scale", min_allowed=1e-4
        )
        if s1 > 1.0:
            raise UVMConfigError(f"RandomResizedCrop.scale[1] must be <= 1.0, got {s1}.")
        r0, r1 = _validate_factor_range(
            self.ratio, name="RandomResizedCrop.ratio", min_allowed=1e-4
        )
        object.__setattr__(self, "scale", (s0, s1))
        object.__setattr__(self, "ratio", (r0, r1))
        if self.interpolation not in ("nearest", "bilinear"):
            raise UVMConfigError(
                f"interpolation must be 'nearest' or 'bilinear', got {self.interpolation!r}."
            )
        mbs = validate_finite_float(self.min_box_size, "RandomResizedCrop.min_box_size")
        if mbs < 0.0:
            raise UVMConfigError("RandomResizedCrop.min_box_size must be >= 0.0.")
        mv = _validate_probability(self.min_visibility, "RandomResizedCrop.min_visibility")
        object.__setattr__(self, "min_box_size", mbs)
        object.__setattr__(self, "min_visibility", mv)

    def _sample_crop_params(
        self, h_src: int, w_src: int, generator: torch.Generator
    ) -> tuple[int, int, int, int]:
        area = float(h_src * w_src)
        log_r0, log_r1 = math.log(self.ratio[0]), math.log(self.ratio[1])
        for _ in range(10):
            target_area = area * _uniform(generator, self.scale[0], self.scale[1])
            aspect = math.exp(_uniform(generator, log_r0, log_r1))
            cw = int(round(math.sqrt(target_area * aspect)))
            ch = int(round(math.sqrt(target_area / aspect)))
            if 1 <= cw <= w_src and 1 <= ch <= h_src:
                top = int(
                    torch.randint(0, h_src - ch + 1, (1,), generator=generator, device="cpu").item()
                )
                left = int(
                    torch.randint(0, w_src - cw + 1, (1,), generator=generator, device="cpu").item()
                )
                return top, left, ch, cw

        # Fallback central crop preserving aspect ratio
        in_ratio = float(w_src) / float(h_src)
        if in_ratio < self.ratio[0]:
            cw = w_src
            ch = max(1, min(h_src, int(round(cw / self.ratio[0]))))
        elif in_ratio > self.ratio[1]:
            ch = h_src
            cw = max(1, min(w_src, int(round(ch * self.ratio[1]))))
        else:
            cw, ch = w_src, h_src
        top = (h_src - ch) // 2
        left = (w_src - cw) // 2
        return top, left, ch, cw

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, seg, det = _extract_sample_parts(sample)
        chw, layout = _to_chw_tensor(img)
        _, h_src, w_src = chw.shape
        top, left, ch, cw = self._sample_crop_params(h_src, w_src, generator)
        cropped = chw[:, top : top + ch, left : left + cw]
        h_dst, w_dst = self.target_size
        resized = _resize_chw_tensor(cropped, target_hw=(h_dst, w_dst), mode=self.interpolation)
        new_img = _wrap_chw_tensor(resized, template=img, target_layout=layout)
        if seg is not None:
            cropped_mask = seg.mask.tensor[top : top + ch, left : left + cw].unsqueeze(0)
            resized_mask = _resize_chw_tensor(
                cropped_mask, target_hw=(h_dst, w_dst), mode="nearest"
            ).squeeze(0)
            new_mask = _wrap_mask_hw(resized_mask, template=seg.mask)
            return _rebuild_sample(sample, image=new_img, mask=new_mask)
        if det is None:
            return _rebuild_sample(sample, image=new_img)

        xyxy = _ann_to_xyxy_abs(det.annotation)
        keep_mask: torch.Tensor | None = None
        if xyxy.shape[0] > 0:
            x1, y1, x2, y2 = xyxy.unbind(dim=-1)
            orig_area = (x2 - x1) * (y2 - y1)
            cx1 = torch.clamp(x1 - float(left), 0.0, float(cw))
            cy1 = torch.clamp(y1 - float(top), 0.0, float(ch))
            cx2 = torch.clamp(x2 - float(left), 0.0, float(cw))
            cy2 = torch.clamp(y2 - float(top), 0.0, float(ch))

            sx = float(w_dst) / float(cw)
            sy = float(h_dst) / float(ch)
            sx1, sy1, sx2, sy2 = cx1 * sx, cy1 * sy, cx2 * sx, cy2 * sy
            bw = sx2 - sx1
            bh = sy2 - sy1
            c_area = (cx2 - cx1) * (cy2 - cy1)
            vis = c_area / torch.clamp(orig_area, min=1e-12)
            keep_mask = (bw > 0.0) & (bh > 0.0) & (bw >= self.min_box_size) & (
                bh >= self.min_box_size
            )
            if self.min_visibility > 0.0:
                keep_mask = keep_mask & (vis >= self.min_visibility)
            xyxy = torch.stack((sx1, sy1, sx2, sy2), dim=-1)

        new_ann = _xyxy_abs_to_annotation(
            xyxy, keep_mask=keep_mask, new_size_hw=(h_dst, w_dst), template=det.annotation
        )
        return _rebuild_sample(sample, image=new_img, annotation=new_ann)


def _photometric_setup(
    img: VisionImage, *, allow_grayscale: bool, allow_multispectral: bool, op_name: str
) -> tuple[torch.Tensor, ImageLayout, float, float]:
    if img.range_policy == PixelRangePolicy.NORMALIZED_FLOAT:
        raise UVMConfigError(
            f"{op_name} requires unnormalized pixel inputs; call image.denormalize() "
            "before photometric augmentation."
        )
    if not allow_multispectral and img.channel_semantics == ChannelSemantics.MULTISPECTRAL:
        raise UVMConfigError(f"{op_name} does not support MULTISPECTRAL images.")
    if not allow_grayscale and img.channel_semantics == ChannelSemantics.GRAYSCALE:
        raise UVMConfigError(f"{op_name} does not support GRAYSCALE images.")

    chw, layout = _to_chw_tensor(img)
    if img.range_policy == PixelRangePolicy.UINT8_0_255:
        low, high = 0.0, 255.0
    else:
        low, high = UNNORMALIZED_FLOAT_BOUNDS[img.range_policy]
    return chw, layout, low, high


def _photometric_finish(
    work: torch.Tensor, *, template: VisionImage, layout: ImageLayout, low: float, high: float
) -> VisionImage:
    clamped = torch.clamp(work, low, high)
    if template.range_policy == PixelRangePolicy.UINT8_0_255:
        final_t = clamped.round().to(dtype=torch.uint8)
    elif clamped.dtype != template.tensor.dtype:
        final_t = clamped.to(dtype=template.tensor.dtype)
    else:
        final_t = clamped
    return _wrap_chw_tensor(final_t.contiguous(), template=template, target_layout=layout)


def _rgb_luminance(color_chw: torch.Tensor, semantics: ChannelSemantics) -> torch.Tensor:
    if semantics == ChannelSemantics.BGR:
        return 0.1140 * color_chw[0:1] + 0.5870 * color_chw[1:2] + 0.2989 * color_chw[2:3]
    return 0.2989 * color_chw[0:1] + 0.5870 * color_chw[1:2] + 0.1140 * color_chw[2:3]


@dataclass(frozen=True)
class RandomBrightness:
    """Adjust unnormalized image brightness by a sampled multiplicative factor."""

    brightness: float | tuple[float, float] = 0.2
    p: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "brightness",
            _validate_factor_range(self.brightness, name="RandomBrightness.brightness"),
        )
        object.__setattr__(self, "p", _validate_probability(self.p, "RandomBrightness.p"))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, _, det = _extract_sample_parts(sample)
        chw, layout, low, high = _photometric_setup(
            img, allow_grayscale=True, allow_multispectral=True, op_name="RandomBrightness"
        )
        if not _bernoulli(generator, self.p):
            return sample
        assert isinstance(self.brightness, tuple)
        factor = _uniform(generator, self.brightness[0], self.brightness[1])
        work = chw.to(dtype=torch.float32) if chw.dtype == torch.uint8 else chw.clone()
        if img.range_policy == PixelRangePolicy.FLOAT_MINUS_1_1:
            # Scale in [0, 1] equivalent then map back to [-1, 1]
            work = ((work + 1.0) * 0.5) * factor * 2.0 - 1.0
        elif img.channel_semantics == ChannelSemantics.RGBA:
            work[:3] = work[:3] * factor
        else:
            work = work * factor
        new_img = _photometric_finish(work, template=img, layout=layout, low=low, high=high)
        return _rebuild_sample(sample, image=new_img, annotation=det.annotation if det else None)


@dataclass(frozen=True)
class RandomContrast:
    """Adjust unnormalized image contrast around per-image channel mean."""

    contrast: float | tuple[float, float] = 0.2
    p: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "contrast",
            _validate_factor_range(self.contrast, name="RandomContrast.contrast"),
        )
        object.__setattr__(self, "p", _validate_probability(self.p, "RandomContrast.p"))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, _, det = _extract_sample_parts(sample)
        chw, layout, low, high = _photometric_setup(
            img, allow_grayscale=True, allow_multispectral=True, op_name="RandomContrast"
        )
        if not _bernoulli(generator, self.p):
            return sample
        assert isinstance(self.contrast, tuple)
        factor = _uniform(generator, self.contrast[0], self.contrast[1])
        low_prec = (torch.uint8, torch.float16, torch.bfloat16)
        work = chw.to(dtype=torch.float32) if chw.dtype in low_prec else chw.clone()
        color_c = 3 if img.channel_semantics == ChannelSemantics.RGBA else int(work.shape[0])
        if img.channel_semantics in (
            ChannelSemantics.RGB,
            ChannelSemantics.BGR,
            ChannelSemantics.RGBA,
        ):
            mean_val = _rgb_luminance(work[:3], img.channel_semantics).mean()
            work[:color_c] = (work[:color_c] - mean_val) * factor + mean_val
        else:
            mean_per_ch = work.mean(dim=(-2, -1), keepdim=True)
            work = (work - mean_per_ch) * factor + mean_per_ch
        new_img = _photometric_finish(work, template=img, layout=layout, low=low, high=high)
        return _rebuild_sample(sample, image=new_img, annotation=det.annotation if det else None)


@dataclass(frozen=True)
class RandomSaturation:
    """Adjust unnormalized RGB/BGR/RGBA saturation."""

    saturation: float | tuple[float, float] = 0.2
    p: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "saturation",
            _validate_factor_range(self.saturation, name="RandomSaturation.saturation"),
        )
        object.__setattr__(self, "p", _validate_probability(self.p, "RandomSaturation.p"))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, _, det = _extract_sample_parts(sample)
        chw, layout, low, high = _photometric_setup(
            img, allow_grayscale=False, allow_multispectral=False, op_name="RandomSaturation"
        )
        if not _bernoulli(generator, self.p):
            return sample
        assert isinstance(self.saturation, tuple)
        factor = _uniform(generator, self.saturation[0], self.saturation[1])
        low_prec = (torch.uint8, torch.float16, torch.bfloat16)
        work = chw.to(dtype=torch.float32) if chw.dtype in low_prec else chw.clone()
        lum = _rgb_luminance(work[:3], img.channel_semantics)
        work[:3] = lum + (work[:3] - lum) * factor
        new_img = _photometric_finish(work, template=img, layout=layout, low=low, high=high)
        return _rebuild_sample(sample, image=new_img, annotation=det.annotation if det else None)


@dataclass(frozen=True)
class RandomGrayscale:
    """Convert RGB/BGR/RGBA image to repeated-channel grayscale with probability ``p``."""

    p: float = 0.1

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", _validate_probability(self.p, "RandomGrayscale.p"))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError("generator must be torch.Generator.")
        img, _, det = _extract_sample_parts(sample)
        chw, layout, low, high = _photometric_setup(
            img, allow_grayscale=True, allow_multispectral=False, op_name="RandomGrayscale"
        )
        if not _bernoulli(generator, self.p) or img.channel_semantics == ChannelSemantics.GRAYSCALE:
            return sample
        low_prec = (torch.uint8, torch.float16, torch.bfloat16)
        work = chw.to(dtype=torch.float32) if chw.dtype in low_prec else chw.clone()
        lum = _rgb_luminance(work[:3], img.channel_semantics)
        work[:3] = lum.expand_as(work[:3])
        new_img = _photometric_finish(work, template=img, layout=layout, low=low, high=high)
        return _rebuild_sample(sample, image=new_img, annotation=det.annotation if det else None)


@dataclass(frozen=True)
class VisionAugmentationPipeline:
    """Immutable sequence of deterministic ``VisionAugmentationOp`` transforms."""

    transforms: tuple[VisionAugmentationOp, ...]

    def __init__(self, transforms: Sequence[VisionAugmentationOp]) -> None:
        if isinstance(transforms, (str, bytes)) or not isinstance(transforms, Sequence):
            raise UVMConfigError(
                "VisionAugmentationPipeline.transforms must be a Sequence of VisionAugmentationOp."
            )
        validated: list[VisionAugmentationOp] = []
        for idx, op in enumerate(transforms):
            if not isinstance(op, VisionAugmentationOp):
                raise UVMConfigError(
                    f"transforms[{idx}] ({type(op).__name__}) does not implement "
                    "VisionAugmentationOp."
                )
            validated.append(op)
        object.__setattr__(self, "transforms", tuple(validated))

    def apply(self, sample: VisionSampleT, generator: torch.Generator) -> VisionSampleT:
        """Apply all transforms sequentially using ``generator``."""
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError(
                f"generator must be torch.Generator, got {type(generator).__name__}."
            )
        out = sample
        for op in self.transforms:
            out = op.apply(out, generator)
        return out

    def apply_for_sample(
        self,
        sample: VisionSampleT,
        *,
        base_seed: int,
        epoch: int = 0,
        sample_id: str | int,
    ) -> VisionSampleT:
        """Apply transforms using a deterministic per-(base_seed, epoch, sample_id) generator."""
        gen = create_sample_generator(base_seed, epoch=epoch, sample_id=sample_id)
        return self.apply(sample, gen)


class EpochAwareSampler(DeterministicEpochSampler):
    """Sampler yielding ``(sample_index, epoch)`` pairs for worker-safe epoch propagation.

    Because ``torch.utils.data.DataLoader`` evaluates ``sampler.__iter__()`` in the
    main process at the start of every epoch, yielding ``(index, epoch)`` tuples transmits
    the active epoch explicitly to spawned or persistent worker processes without relying
    on cross-process mutation of pickled dataset objects.
    """

    def __init__(self, sampler: DeterministicEpochSampler) -> None:
        if not isinstance(sampler, DeterministicEpochSampler):
            raise UVMConfigError(
                f"sampler must be DeterministicEpochSampler, got {type(sampler).__name__}."
            )
        super().__init__(
            sampler.num_samples,
            shuffle=sampler.shuffle,
            seed=sampler.seed,
            epoch=sampler.epoch,
            drop_last=sampler.drop_last,
        )
        self._sampler = sampler

    @property
    def sampler(self) -> DeterministicEpochSampler:
        return self._sampler

    def set_epoch(self, epoch: int) -> None:
        """Update the active epoch for subsequent iterations."""
        super().set_epoch(epoch)
        self._sampler.set_epoch(epoch)

    def advance_epoch(self, steps: int = 1) -> int:
        """Advance the active epoch cursor by ``steps`` and sync the wrapped sampler."""
        new_epoch = super().advance_epoch(steps)
        self._sampler.set_epoch(new_epoch)
        return new_epoch

    def __iter__(self) -> Iterator[tuple[int, int]]:  # type: ignore[override]
        ep = self.epoch
        for idx in self.indices_for_epoch(ep):
            yield (idx, ep)

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore checkpointed sampler state."""
        super().load_state_dict(state_dict)
        self._sampler.load_state_dict(state_dict)


class AugmentedVisionDataset:
    """Picklable dataset wrapper applying deterministic, epoch-seeded augmentations."""

    def __init__(
        self,
        dataset: BaseVisionDataset | VisionDatasetSplitSubset,
        pipeline: VisionAugmentationPipeline,
        *,
        base_seed: int,
        epoch: int = 0,
    ) -> None:
        if not isinstance(dataset, (BaseVisionDataset, VisionDatasetSplitSubset)):
            raise UVMConfigError(
                "dataset must be BaseVisionDataset or VisionDatasetSplitSubset, "
                f"got {type(dataset).__name__}."
            )
        if not isinstance(pipeline, VisionAugmentationPipeline):
            raise UVMConfigError(
                f"pipeline must be VisionAugmentationPipeline, got {type(pipeline).__name__}."
            )
        self._dataset = dataset
        self._pipeline = pipeline
        self._base_seed = validate_non_negative_int(base_seed, "base_seed")
        self._epoch = validate_non_negative_int(epoch, "epoch")

    @property
    def dataset(self) -> BaseVisionDataset | VisionDatasetSplitSubset:
        return self._dataset

    @property
    def pipeline(self) -> VisionAugmentationPipeline:
        return self._pipeline

    @property
    def base_seed(self) -> int:
        return self._base_seed

    @property
    def epoch(self) -> int:
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """Set fallback epoch used when indexed by bare ``int`` (single-process usage)."""
        self._epoch = validate_non_negative_int(epoch, "epoch")

    def __len__(self) -> int:
        return len(self._dataset)

    def _entry_sample_id(self, norm_idx: int) -> str:
        entries = (
            self._dataset.entries
            if isinstance(self._dataset, VisionDatasetSplitSubset)
            else self._dataset._entries
        )
        entry = entries[norm_idx]
        if entry.image_id is not None:
            return str(entry.image_id)
        return entry.rel_image_path

    def __getitem__(self, item: int | tuple[int, int]) -> Any:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise UVMConfigError(
                    f"Tuple index must be (sample_index, epoch), got {item!r}."
                )
            raw_idx, raw_epoch = item
            ep = validate_non_negative_int(raw_epoch, "epoch")
        else:
            raw_idx = item
            ep = self._epoch

        idx = (
            validate_positive_int(raw_idx + 1, "index") - 1
            if isinstance(raw_idx, int) and raw_idx >= 0
            else raw_idx
        )
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise UVMConfigError(f"Dataset index must be int, got {raw_idx!r}.")
        n = len(self._dataset)
        norm_idx = idx + n if idx < 0 else idx
        if norm_idx < 0 or norm_idx >= n:
            raise IndexError(f"Dataset index {idx} out of range for size {n}.")

        ds_any: Any = self._dataset
        sample = ds_any[norm_idx]
        sample_id = self._entry_sample_id(norm_idx)
        return self._pipeline.apply_for_sample(
            sample, base_seed=self._base_seed, epoch=ep, sample_id=sample_id
        )


__all__ = [
    "AugmentedVisionDataset",
    "EpochAwareSampler",
    "RandomBrightness",
    "RandomContrast",
    "RandomGrayscale",
    "RandomHorizontalFlip",
    "RandomResizedCrop",
    "RandomRotate90",
    "RandomSaturation",
    "RandomVerticalFlip",
    "Resize",
    "VisionAugmentationOp",
    "VisionAugmentationPipeline",
    "VisionSample",
    "VisionSampleT",
]
