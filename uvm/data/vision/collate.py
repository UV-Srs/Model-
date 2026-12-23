"""Collation configuration, valid-region batch contracts, and sample collation.

Purpose:
    Collate ``AdaptedClassificationSample`` and ``AdaptedDetectionSample`` objects
    into uniform or explicit top-left-padded ``CollatedClassificationBatch`` and
    ``CollatedDetectionBatch`` containers with immutable ``VisionCollationConfig``
    reproducibility tracking and formal ``valid_pixel_mask`` / ``valid_regions``
    contracts.

Dependencies:
    ``collections.abc``, ``dataclasses``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.*``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from uvm.core.device import devices_match, ensure_same_device, move_to_device, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import (
    ClassVocabulary,
    canonical_json_sha256,
    unfreeze_to_json,
    validate_finite_float,
    validate_positive_int,
)
from uvm.data.vision.contracts import (
    _validate_pad_value_for_spec,
    _WorkerPayload,
    reconstruct_worker_sample,
)
from uvm.data.vision.validation import (
    extract_detection_flags,
    validate_detection_flag_mutual_exclusion,
)
from uvm.vision.adapters import (
    AdaptedClassificationSample,
    AdaptedCountingSample,
    AdaptedDetectionSample,
    AdaptedRegressionSample,
    AdaptedSegmentationSample,
)
from uvm.vision.annotations import BoundingBoxes, DetectionAnnotation, DetectionBatch
from uvm.vision.core import (
    UNNORMALIZED_FLOAT_BOUNDS,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionInputSpec,
    validate_image_size,
)
from uvm.vision.inputs import VisionImage, VisionImageBatch

PadPlacement = Literal["top_left"]


@dataclass(frozen=True)
class VisionCollationConfig:
    """Immutable, serializable collation configuration separate from dataset config."""

    input_spec: VisionInputSpec | None = None
    pad_to_max: bool = False
    pad_to_divisible: int | None = None
    pad_value: float = 0.0
    pad_placement: PadPlacement = "top_left"

    def __post_init__(self) -> None:
        if self.input_spec is not None and not isinstance(self.input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec or None, got {type(self.input_spec).__name__}."
            )
        if not isinstance(self.pad_to_max, bool):
            raise UVMConfigError("pad_to_max must be a bool.")
        div = (
            validate_positive_int(self.pad_to_divisible, "pad_to_divisible")
            if self.pad_to_divisible is not None
            else None
        )
        if self.pad_placement != "top_left":
            raise UVMConfigError(
                f"Unsupported pad_placement {self.pad_placement!r}; only 'top_left' is supported."
            )
        if (
            self.input_spec is not None
            and self.input_spec.size_divisibility is not None
            and div is not None
            and div % self.input_spec.size_divisibility != 0
        ):
            raise UVMConfigError(
                f"pad_to_divisible={div} must be divisible by "
                f"input_spec.size_divisibility={self.input_spec.size_divisibility}."
            )
        if self.input_spec is not None:
            pad_f = _validate_pad_value_for_spec(self.pad_value, self.input_spec)
        else:
            pad_f = validate_finite_float(self.pad_value, "VisionCollationConfig.pad_value")

        object.__setattr__(self, "pad_to_divisible", div)
        object.__setattr__(self, "pad_value", pad_f)

    def to_dict(self) -> dict[str, Any]:
        """Serialize collation contract into JSON-safe primitives."""
        return {
            "input_spec": self.input_spec.to_dict() if self.input_spec is not None else None,
            "pad_to_max": self.pad_to_max,
            "pad_to_divisible": self.pad_to_divisible,
            "pad_value": self.pad_value,
            "pad_placement": self.pad_placement,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VisionCollationConfig:
        """Deserialize and validate a ``VisionCollationConfig`` mapping."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"VisionCollationConfig payload must be a Mapping, got {type(payload).__name__}."
            )
        allowed = {
            "input_spec",
            "pad_to_max",
            "pad_to_divisible",
            "pad_value",
            "pad_placement",
        }
        unknown = sorted(set(payload.keys()) - allowed)
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in VisionCollationConfig payload: {unknown!r}."
            )
        raw_spec = payload.get("input_spec")
        spec = (
            raw_spec
            if raw_spec is None or isinstance(raw_spec, VisionInputSpec)
            else VisionInputSpec.from_dict(raw_spec)
        )
        return cls(
            input_spec=spec,
            pad_to_max=payload.get("pad_to_max", False),
            pad_to_divisible=payload.get("pad_to_divisible"),
            pad_value=payload.get("pad_value", 0.0),
            pad_placement=payload.get("pad_placement", "top_left"),
        )

    def compute_hash(self) -> str:
        """Return deterministic SHA-256 hash covering all batch-collation settings."""
        return canonical_json_sha256(self.to_dict(), label="VisionCollationConfig")


def _serialize_image_batch_state(images: VisionImageBatch) -> dict[str, Any]:
    return {
        "tensor": images.tensor,
        "layout": images.layout.value,
        "channel_semantics": images.channel_semantics.value,
        "range_policy": images.range_policy.value,
        "normalization": (
            images.normalization.to_dict() if images.normalization is not None else None
        ),
        "metadata": unfreeze_to_json(images.metadata, "VisionImageBatch.metadata"),
    }


def _restore_image_batch_state(state: Mapping[str, Any]) -> VisionImageBatch:
    raw_norm = state["normalization"]
    norm = ImageNormalization.from_dict(raw_norm) if raw_norm is not None else None
    return VisionImageBatch(
        tensor=state["tensor"],
        channel_semantics=ChannelSemantics(state["channel_semantics"]),
        range_policy=PixelRangePolicy(state["range_policy"]),
        layout=ImageLayout(state["layout"]),
        normalization=norm,
        metadata=state["metadata"],
    )


def _validate_valid_regions_and_mask(
    *,
    images: VisionImageBatch,
    original_sizes: tuple[tuple[int, int], ...],
    valid_regions: tuple[tuple[int, int, int, int], ...],
    valid_pixel_mask: torch.Tensor,
    context: str,
) -> None:
    b = images.batch_size
    h_c, w_c = images.spatial_size
    if len(original_sizes) != b:
        raise UVMShapeError(
            f"{context}.original_sizes length ({len(original_sizes)}) mismatches batch_size ({b})."
        )
    if len(valid_regions) != b:
        raise UVMShapeError(
            f"{context}.valid_regions length ({len(valid_regions)}) mismatches batch_size ({b})."
        )
    if not isinstance(valid_pixel_mask, torch.Tensor) or valid_pixel_mask.dtype != torch.bool:
        raise UVMConfigError(f"{context}.valid_pixel_mask must be a torch.bool tensor.")
    if valid_pixel_mask.shape != (b, h_c, w_c):
        raise UVMShapeError(
            f"{context}.valid_pixel_mask must have shape {(b, h_c, w_c)}, "
            f"got {tuple(valid_pixel_mask.shape)}."
        )
    if not devices_match(valid_pixel_mask.device, images.device):
        ensure_same_device(images.tensor, valid_pixel_mask)
    for idx, (orig_hw, region) in enumerate(zip(original_sizes, valid_regions, strict=True)):
        h_o, w_o = validate_image_size(orig_hw)
        if h_o > h_c or w_o > w_c:
            raise UVMShapeError(
                f"{context}.original_sizes[{idx}]={(h_o, w_o)} exceeds canvas {(h_c, w_c)}."
            )
        if len(region) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in region):
            raise UVMConfigError(f"{context}.valid_regions[{idx}] must be 4 ints, got {region!r}.")
        vx0, vy0, vx1, vy1 = region
        if not (0 <= vx0 < vx1 <= w_o and 0 <= vy0 < vy1 <= h_o):
            raise UVMShapeError(
                f"{context}.valid_regions[{idx}]={region} is invalid for sample size {(h_o, w_o)}."
            )
        mask_i = valid_pixel_mask[idx]
        expected_area = (vx1 - vx0) * (vy1 - vy0)
        with torch.no_grad():
            inside_all_true = bool(torch.all(mask_i[vy0:vy1, vx0:vx1]).item())
            total_true = int(mask_i.sum().item())
        if not inside_all_true or total_true != expected_area:
            raise UVMDataValidationError(
                f"{context}.valid_pixel_mask[{idx}] contents do not match declared "
                f"valid_regions[{idx}]={region} (expected {expected_area} True pixels strictly "
                f"inside region, got inside_all_true={inside_all_true}, total_true={total_true})."
            )


@dataclass(frozen=True)
class CollatedClassificationBatch:
    """Validated collated classification batch with explicit padded valid-region metadata."""

    images: VisionImageBatch
    labels: torch.Tensor
    original_sizes: tuple[tuple[int, int], ...]
    valid_regions: tuple[tuple[int, int, int, int], ...]
    valid_pixel_mask: torch.Tensor
    image_ids: tuple[str | int | None, ...]
    collation_config: VisionCollationConfig

    def _validate_state(self) -> None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError(
                f"images must be VisionImageBatch, got {type(self.images).__name__}."
            )
        self.images.validate()
        if not isinstance(self.collation_config, VisionCollationConfig):
            raise UVMConfigError("collation_config must be VisionCollationConfig.")
        b = self.images.batch_size
        if (
            not isinstance(self.labels, torch.Tensor)
            or self.labels.dtype != torch.int64
            or self.labels.ndim != 1
            or int(self.labels.shape[0]) != b
        ):
            raise UVMShapeError(
                f"CollatedClassificationBatch.labels must be int64 tensor of shape ({b},)."
            )
        if not devices_match(self.labels.device, self.images.device):
            ensure_same_device(self.images.tensor, self.labels)
        if int(self.labels.min().item()) < 0:
            raise UVMDataValidationError("Collated classification labels must be >= 0.")
        if len(self.image_ids) != b:
            raise UVMShapeError("image_ids length must match batch_size.")
        _validate_valid_regions_and_mask(
            images=self.images,
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=self.valid_pixel_mask,
            context="CollatedClassificationBatch",
        )

    def validate(self) -> None:
        """Re-verify image batch, labels, valid regions, and pixel mask."""
        self._validate_state()

    def __post_init__(self) -> None:
        self._validate_state()

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def device(self) -> torch.device:
        return self.images.device

    @property
    def has_padding(self) -> bool:
        canvas = self.images.spatial_size
        return any(
            orig != canvas or reg != (0, 0, canvas[1], canvas[0])
            for orig, reg in zip(self.original_sizes, self.valid_regions, strict=True)
        )

    @property
    def collation_config_hash(self) -> str:
        return self.collation_config.compute_hash()

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        """Verify class labels lie within ``vocabulary`` bounds."""
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        self.validate()
        max_lbl = int(self.labels.max().item())
        if max_lbl >= vocabulary.num_classes:
            raise UVMDataValidationError(
                f"Collated label {max_lbl} out of range for ClassVocabulary "
                f"num_classes={vocabulary.num_classes}."
            )

    def to(self, device: str | torch.device | None) -> CollatedClassificationBatch:
        """Transfer images, labels, and valid mask cleanly onto ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return CollatedClassificationBatch(
            images=self.images.to(target),
            labels=move_to_device(self.labels, target),
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=move_to_device(self.valid_pixel_mask, target),
            image_ids=self.image_ids,
            collation_config=self.collation_config,
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "images_state": _serialize_image_batch_state(self.images),
            "labels": self.labels,
            "original_sizes": self.original_sizes,
            "valid_regions": self.valid_regions,
            "valid_pixel_mask": self.valid_pixel_mask,
            "image_ids": self.image_ids,
            "collation_config": self.collation_config,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "images", _restore_image_batch_state(state["images_state"]))
        object.__setattr__(self, "labels", state["labels"])
        object.__setattr__(self, "original_sizes", state["original_sizes"])
        object.__setattr__(self, "valid_regions", state["valid_regions"])
        object.__setattr__(self, "valid_pixel_mask", state["valid_pixel_mask"])
        object.__setattr__(self, "image_ids", state["image_ids"])
        object.__setattr__(self, "collation_config", state["collation_config"])
        self._validate_state()


@dataclass(frozen=True)
class CollatedDetectionBatch:
    """Validated collated detection batch preserving original boxes and valid pixel regions."""

    images: VisionImageBatch
    targets: DetectionBatch
    original_sizes: tuple[tuple[int, int], ...]
    valid_regions: tuple[tuple[int, int, int, int], ...]
    valid_pixel_mask: torch.Tensor
    gt_is_difficult: tuple[torch.Tensor, ...]
    gt_is_crowd: tuple[torch.Tensor, ...]
    gt_is_ignored: tuple[torch.Tensor, ...]
    collation_config: VisionCollationConfig

    def _validate_state(self) -> None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError("images must be VisionImageBatch.")
        if not isinstance(self.targets, DetectionBatch):
            raise UVMConfigError("targets must be DetectionBatch.")
        if not isinstance(self.collation_config, VisionCollationConfig):
            raise UVMConfigError("collation_config must be VisionCollationConfig.")
        self.targets.validate_against_image_batch(self.images)
        _validate_valid_regions_and_mask(
            images=self.images,
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=self.valid_pixel_mask,
            context="CollatedDetectionBatch",
        )
        b = self.images.batch_size
        if (
            len(self.gt_is_difficult) != b
            or len(self.gt_is_crowd) != b
            or len(self.gt_is_ignored) != b
        ):
            raise UVMShapeError(
                "Per-image difficult/crowd/ignored sequences must match batch_size."
            )
        for idx in range(b):
            num_obj = self.targets.annotations[idx].num_objects
            d_t = self.gt_is_difficult[idx]
            c_t = self.gt_is_crowd[idx]
            i_t = self.gt_is_ignored[idx]
            for name, t in (("gt_is_difficult", d_t), ("gt_is_crowd", c_t), ("gt_is_ignored", i_t)):
                if (
                    not isinstance(t, torch.Tensor)
                    or t.dtype != torch.bool
                    or t.shape != (num_obj,)
                ):
                    raise UVMShapeError(
                        f"{name}[{idx}] must be torch.bool tensor of shape ({num_obj},)."
                    )
                if not devices_match(t.device, self.images.device):
                    ensure_same_device(self.images.tensor, t)
            if bool(torch.any(d_t & c_t).item()):
                raise UVMDataValidationError(
                    f"CollatedDetectionBatch image {idx} has object marked both difficult and "
                    "crowd."
                )
            if not torch.equal(i_t, d_t | c_t):
                raise UVMDataValidationError(
                    f"CollatedDetectionBatch.gt_is_ignored[{idx}] must equal "
                    "gt_is_difficult | gt_is_crowd."
                )
            # Boxes must lie within the declared valid spatial region of sample idx.
            if num_obj > 0:
                vx0, vy0, vx1, vy1 = self.valid_regions[idx]
                tol = self.targets.annotations[idx].boxes.tolerance
                boxes = self.targets.annotations[idx].boxes.boxes
                with torch.no_grad():
                    in_valid = (
                        bool(torch.all(boxes[:, 0] >= float(vx0) - tol).item())
                        and bool(torch.all(boxes[:, 1] >= float(vy0) - tol).item())
                        and bool(torch.all(boxes[:, 2] <= float(vx1) + tol).item())
                        and bool(torch.all(boxes[:, 3] <= float(vy1) + tol).item())
                    )
                if not in_valid:
                    raise UVMDataValidationError(
                        f"Detection boxes for sample {idx} extend outside valid_region "
                        f"{self.valid_regions[idx]}."
                    )

    def validate(self) -> None:
        """Re-verify image batch, targets, valid pixel regions, and ignore flags."""
        self._validate_state()

    def __post_init__(self) -> None:
        self._validate_state()

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def device(self) -> torch.device:
        return self.images.device

    @property
    def has_padding(self) -> bool:
        canvas = self.images.spatial_size
        return any(
            orig != canvas or reg != (0, 0, canvas[1], canvas[0])
            for orig, reg in zip(self.original_sizes, self.valid_regions, strict=True)
        )

    @property
    def collation_config_hash(self) -> str:
        return self.collation_config.compute_hash()

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        self.validate()
        self.targets.validate_against_vocabulary(vocabulary)

    def to(self, device: str | torch.device | None) -> CollatedDetectionBatch:
        """Transfer images, detection targets, masks, and flag tensors onto ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return CollatedDetectionBatch(
            images=self.images.to(target),
            targets=self.targets.to(target),
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=move_to_device(self.valid_pixel_mask, target),
            gt_is_difficult=tuple(move_to_device(t, target) for t in self.gt_is_difficult),
            gt_is_crowd=tuple(move_to_device(t, target) for t in self.gt_is_crowd),
            gt_is_ignored=tuple(move_to_device(t, target) for t in self.gt_is_ignored),
            collation_config=self.collation_config,
        )

    def __getstate__(self) -> dict[str, Any]:
        ann_states = [
            (
                ann.boxes.boxes,
                ann.boxes.image_size,
                ann.boxes.tolerance,
                ann.labels,
                ann.image_id,
                ann.num_classes,
                unfreeze_to_json(ann.metadata, "DetectionAnnotation.metadata"),
            )
            for ann in self.targets.annotations
        ]
        return {
            "images_state": _serialize_image_batch_state(self.images),
            "ann_states": ann_states,
            "original_sizes": self.original_sizes,
            "valid_regions": self.valid_regions,
            "valid_pixel_mask": self.valid_pixel_mask,
            "gt_is_difficult": self.gt_is_difficult,
            "gt_is_crowd": self.gt_is_crowd,
            "gt_is_ignored": self.gt_is_ignored,
            "collation_config": self.collation_config,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        anns = tuple(
            DetectionAnnotation(
                boxes=BoundingBoxes(
                    boxes=boxes_t,
                    image_size=img_sz,
                    coordinate_system=CoordinateSystem.ABSOLUTE,
                    box_format=BoxFormat.XYXY,
                    tolerance=tol,
                ),
                labels=lbls_t,
                image_id=img_id,
                num_classes=nc,
                metadata=meta,
            )
            for boxes_t, img_sz, tol, lbls_t, img_id, nc, meta in state["ann_states"]
        )
        object.__setattr__(self, "images", _restore_image_batch_state(state["images_state"]))
        object.__setattr__(self, "targets", DetectionBatch(annotations=anns))
        object.__setattr__(self, "original_sizes", state["original_sizes"])
        object.__setattr__(self, "valid_regions", state["valid_regions"])
        object.__setattr__(self, "valid_pixel_mask", state["valid_pixel_mask"])
        object.__setattr__(self, "gt_is_difficult", state["gt_is_difficult"])
        object.__setattr__(self, "gt_is_crowd", state["gt_is_crowd"])
        object.__setattr__(self, "gt_is_ignored", state["gt_is_ignored"])
        object.__setattr__(self, "collation_config", state["collation_config"])
        self._validate_state()


def _resolve_collation_config(
    *,
    config: VisionCollationConfig | None,
    input_spec: VisionInputSpec | None,
    pad_to_max: bool,
    pad_to_divisible: int | None,
    pad_value: float,
    pad_placement: PadPlacement,
) -> VisionCollationConfig:
    if config is not None:
        if not isinstance(config, VisionCollationConfig):
            raise UVMConfigError(
                f"config must be VisionCollationConfig or None, got {type(config).__name__}."
            )
        if (
            input_spec is not None
            or pad_to_max
            or pad_to_divisible is not None
            or pad_value != 0.0
            or pad_placement != "top_left"
        ):
            raise UVMConfigError(
                "Pass either 'config=VisionCollationConfig(...)' or individual collation kwargs, "
                "not both."
            )
        return config
    return VisionCollationConfig(
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )


def _extract_sample_valid_region(img: VisionImage) -> tuple[int, int, int, int]:
    h, w = img.spatial_size
    if "valid_region" not in img.metadata:
        return (0, 0, w, h)
    raw = img.metadata["valid_region"]
    if (
        isinstance(raw, (str, bytes))
        or not isinstance(raw, Sequence)
        or len(raw) != 4
        or any(isinstance(v, bool) or not isinstance(v, int) for v in raw)
    ):
        raise UVMDataValidationError(
            f"VisionImage.metadata['valid_region'] must contain 4 integers, got {raw!r}."
        )
    vx0, vy0, vx1, vy1 = int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])
    if not (0 <= vx0 < vx1 <= w and 0 <= vy0 < vy1 <= h):
        raise UVMDataValidationError(
            f"VisionImage.metadata['valid_region']={raw!r} invalid for spatial_size={(h, w)}."
        )
    return (vx0, vy0, vx1, vy1)


def _compute_channel_fill_tensor(
    *,
    pad_value: float,
    first_img: VisionImage,
) -> torch.Tensor:
    c = first_img.channels
    policy = first_img.range_policy
    norm = first_img.normalization
    if policy == PixelRangePolicy.UINT8_0_255:
        if pad_value < 0.0 or pad_value > 255.0:
            raise UVMConfigError(
                f"pad_value={pad_value} out of uint8_0_255 bounds [0, 255]."
            )
        fill = torch.full((c,), int(round(pad_value)), dtype=torch.uint8, device=first_img.device)
    elif policy == PixelRangePolicy.NORMALIZED_FLOAT:
        assert norm is not None
        low, high = UNNORMALIZED_FLOAT_BOUNDS[norm.source_range]
        if pad_value < low or pad_value > high:
            raise UVMConfigError(
                f"pad_value={pad_value} out of source_range={norm.source_range.value!r} "
                f"bounds [{low}, {high}]."
            )
        mean_t = torch.tensor(norm.mean, dtype=first_img.dtype, device=first_img.device)
        std_t = torch.tensor(norm.std, dtype=first_img.dtype, device=first_img.device)
        fill = (float(pad_value) - mean_t) / std_t
    else:
        low, high = UNNORMALIZED_FLOAT_BOUNDS[policy]
        if pad_value < low or pad_value > high:
            raise UVMConfigError(
                f"pad_value={pad_value} out of range_policy={policy.value!r} "
                f"bounds [{low}, {high}]."
            )
        fill = torch.full((c,), float(pad_value), dtype=first_img.dtype, device=first_img.device)

    if first_img.layout == ImageLayout.CHW:
        return fill.view(c, 1, 1)
    return fill.view(1, 1, c)


def _collate_images(
    images: Sequence[VisionImage],
    *,
    cfg: VisionCollationConfig,
) -> tuple[
    VisionImageBatch,
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int, int, int], ...],
    torch.Tensor,
]:
    if not images:
        raise UVMDataValidationError("Cannot collate an empty sequence of samples.")
    first = images[0]
    first.validate()
    orig_sizes: list[tuple[int, int]] = []
    regions: list[tuple[int, int, int, int]] = []

    for idx, img in enumerate(images):
        img.validate()
        if img.layout != first.layout:
            raise UVMShapeError(
                f"Sample {idx} layout {img.layout.value!r} mismatches sample 0 "
                f"{first.layout.value!r}."
            )
        if img.channel_semantics != first.channel_semantics or img.channels != first.channels:
            raise UVMShapeError(
                f"Sample {idx} channel contract mismatches sample 0."
            )
        if img.range_policy != first.range_policy or img.normalization != first.normalization:
            raise UVMDataValidationError(
                f"Sample {idx} range_policy/normalization mismatches sample 0."
            )
        if img.dtype != first.dtype:
            raise UVMDataValidationError(
                f"Sample {idx} dtype {img.dtype} mismatches sample 0 {first.dtype}."
            )
        if not devices_match(img.device, first.device):
            raise UVMDataValidationError(
                f"Sample {idx} device {img.device} mismatches sample 0 {first.device}."
            )
        orig_sizes.append(img.spatial_size)
        regions.append(_extract_sample_valid_region(img))

    if cfg.pad_to_max:
        target_h = max(h for h, _ in orig_sizes)
        target_w = max(w for _, w in orig_sizes)
    else:
        first_hw = orig_sizes[0]
        for idx, hw in enumerate(orig_sizes[1:], start=1):
            if hw != first_hw:
                raise UVMShapeError(
                    f"Sample {idx} spatial_size {hw} mismatches sample 0 {first_hw}; "
                    "pass pad_to_max=True or configure sample resizing."
                )
        target_h, target_w = first_hw

    if cfg.pad_to_divisible is not None:
        div = cfg.pad_to_divisible
        target_h = ((target_h + div - 1) // div) * div
        target_w = ((target_w + div - 1) // div) * div

    if any((h, w) != (target_h, target_w) for h, w in orig_sizes):
        fill_t = _compute_channel_fill_tensor(pad_value=cfg.pad_value, first_img=first)
        padded_images: list[VisionImage] = []
        for img in images:
            h_i, w_i = img.spatial_size
            if (h_i, w_i) == (target_h, target_w):
                padded_images.append(img)
                continue
            if img.layout == ImageLayout.CHW:
                canvas = fill_t.expand(img.channels, target_h, target_w).clone()
                canvas[:, :h_i, :w_i] = img.tensor
            else:
                canvas = fill_t.expand(target_h, target_w, img.channels).clone()
                canvas[:h_i, :w_i, :] = img.tensor
            padded_images.append(
                VisionImage(
                    tensor=canvas,
                    channel_semantics=img.channel_semantics,
                    range_policy=img.range_policy,
                    layout=img.layout,
                    normalization=img.normalization,
                    metadata=img.metadata,
                )
            )
        img_batch = VisionImageBatch.from_images(padded_images)
    else:
        img_batch = VisionImageBatch.from_images(list(images))

    if cfg.input_spec is not None:
        cfg.input_spec.validate_batch(img_batch)

    valid_mask = torch.zeros(
        (len(images), target_h, target_w), dtype=torch.bool, device=img_batch.device
    )
    for idx, (vx0, vy0, vx1, vy1) in enumerate(regions):
        valid_mask[idx, vy0:vy1, vx0:vx1] = True

    return img_batch, tuple(orig_sizes), tuple(regions), valid_mask


def collate_classification_samples(
    samples: Sequence[AdaptedClassificationSample | _WorkerPayload],
    *,
    config: VisionCollationConfig | None = None,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> CollatedClassificationBatch:
    """Collate classification samples into ``CollatedClassificationBatch``."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise UVMConfigError(
            "samples must be a sequence of AdaptedClassificationSample, "
            f"got {type(samples).__name__}."
        )
    if not samples:
        raise UVMDataValidationError("collate_classification_samples() requires >= 1 sample.")
    cfg = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )

    resolved_samples: list[AdaptedClassificationSample] = []
    for idx, item in enumerate(samples):
        if isinstance(item, _WorkerPayload):
            converted = reconstruct_worker_sample(item)
            if not isinstance(converted, AdaptedClassificationSample):
                raise UVMConfigError("Worker payload does not contain classification sample.")
            resolved_samples.append(converted)
        elif isinstance(item, AdaptedClassificationSample):
            resolved_samples.append(item)
        else:
            raise UVMConfigError(
                f"samples[{idx}] must be AdaptedClassificationSample, got {type(item).__name__}."
            )

    img_batch, orig_sizes, valid_regions, valid_mask = _collate_images(
        [s.image for s in resolved_samples], cfg=cfg
    )
    labels_t = torch.tensor(
        [s.label for s in resolved_samples], dtype=torch.int64, device=img_batch.device
    )
    image_ids = tuple(s.image.metadata.get("image_id") for s in resolved_samples)
    return CollatedClassificationBatch(
        images=img_batch,
        labels=labels_t,
        original_sizes=orig_sizes,
        valid_regions=valid_regions,
        valid_pixel_mask=valid_mask,
        image_ids=image_ids,
        collation_config=cfg,
    )


def collate_detection_samples(
    samples: Sequence[AdaptedDetectionSample | _WorkerPayload],
    *,
    config: VisionCollationConfig | None = None,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> CollatedDetectionBatch:
    """Collate detection samples preserving original coordinates and valid regions."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise UVMConfigError(
            f"samples must be a sequence of AdaptedDetectionSample, got {type(samples).__name__}."
        )
    if not samples:
        raise UVMDataValidationError("collate_detection_samples() requires >= 1 sample.")
    cfg = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )

    resolved_samples: list[AdaptedDetectionSample] = []
    for idx, item in enumerate(samples):
        if isinstance(item, _WorkerPayload):
            converted = reconstruct_worker_sample(item)
            if not isinstance(converted, AdaptedDetectionSample):
                raise UVMConfigError("Worker payload does not contain detection sample.")
            resolved_samples.append(converted)
        elif isinstance(item, AdaptedDetectionSample):
            resolved_samples.append(item)
        else:
            raise UVMConfigError(
                f"samples[{idx}] must be AdaptedDetectionSample, got {type(item).__name__}."
            )

    img_batch, orig_sizes, valid_regions, valid_mask = _collate_images(
        [s.image for s in resolved_samples], cfg=cfg
    )
    canvas_hw = img_batch.spatial_size
    updated_anns: list[DetectionAnnotation] = []
    diff_list: list[torch.Tensor] = []
    crowd_list: list[torch.Tensor] = []
    ignored_list: list[torch.Tensor] = []

    for s in resolved_samples:
        ann = s.annotation
        ann.validate()
        if ann.image_size != canvas_hw:
            # Top-left padding extends canvas bottom/right while preserving pixel coordinates.
            padded_bb = BoundingBoxes(
                boxes=ann.boxes.boxes,
                image_size=canvas_hw,
                coordinate_system=CoordinateSystem.ABSOLUTE,
                box_format=BoxFormat.XYXY,
                tolerance=ann.boxes.tolerance,
            )
            ann = DetectionAnnotation(
                boxes=padded_bb,
                labels=ann.labels,
                image_id=ann.image_id,
                num_classes=ann.num_classes,
                metadata=ann.metadata,
            )
        diff_t, crowd_t = extract_detection_flags(ann, device=img_batch.device)
        validate_detection_flag_mutual_exclusion(
            [bool(v) for v in diff_t.tolist()],
            [bool(v) for v in crowd_t.tolist()],
            context="collate_detection_samples",
        )
        updated_anns.append(ann)
        diff_list.append(diff_t)
        crowd_list.append(crowd_t)
        ignored_list.append(diff_t | crowd_t)

    targets = DetectionBatch.from_annotations(updated_anns)
    return CollatedDetectionBatch(
        images=img_batch,
        targets=targets,
        original_sizes=orig_sizes,
        valid_regions=valid_regions,
        valid_pixel_mask=valid_mask,
        gt_is_difficult=tuple(diff_list),
        gt_is_crowd=tuple(crowd_list),
        gt_is_ignored=tuple(ignored_list),
        collation_config=cfg,
    )


class _ClassificationCollateFn:
    def __init__(self, config: VisionCollationConfig) -> None:
        self._config = config

    def __call__(
        self, samples: Sequence[AdaptedClassificationSample | _WorkerPayload]
    ) -> CollatedClassificationBatch:
        return collate_classification_samples(samples, config=self._config)


class _DetectionCollateFn:
    def __init__(self, config: VisionCollationConfig) -> None:
        self._config = config

    def __call__(
        self, samples: Sequence[AdaptedDetectionSample | _WorkerPayload]
    ) -> CollatedDetectionBatch:
        return collate_detection_samples(samples, config=self._config)


def make_classification_collate_fn(
    config: VisionCollationConfig | None = None,
    *,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> Callable[
    [Sequence[AdaptedClassificationSample | _WorkerPayload]], CollatedClassificationBatch
]:
    """Build a picklable collate callable bound to ``VisionCollationConfig``."""
    resolved = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    return _ClassificationCollateFn(resolved)


def make_detection_collate_fn(
    config: VisionCollationConfig | None = None,
    *,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> Callable[[Sequence[AdaptedDetectionSample | _WorkerPayload]], CollatedDetectionBatch]:
    """Build a picklable detection collate callable bound to ``VisionCollationConfig``."""
    resolved = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    return _DetectionCollateFn(resolved)


@dataclass(frozen=True)
class CollatedSegmentationBatch:
    """Collated semantic segmentation batch with ``ignore_index`` padding."""

    images: VisionImageBatch
    masks: torch.Tensor
    num_classes: int
    ignore_index: int
    original_sizes: tuple[tuple[int, int], ...]
    valid_regions: tuple[tuple[int, int, int, int], ...]
    valid_pixel_mask: torch.Tensor
    image_ids: tuple[str | int | None, ...]
    collation_config: VisionCollationConfig

    def _validate_state(self) -> None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError(
                f"images must be VisionImageBatch, got {type(self.images).__name__}."
            )
        self.images.validate()
        if not isinstance(self.collation_config, VisionCollationConfig):
            raise UVMConfigError("collation_config must be VisionCollationConfig.")
        b = self.images.batch_size
        h, w = self.images.spatial_size
        if type(self.num_classes) is not int or self.num_classes < 1:
            raise UVMConfigError(f"num_classes must be >= 1 int, got {self.num_classes!r}.")
        if type(self.ignore_index) is not int or self.ignore_index < 0:
            raise UVMConfigError(
                f"ignore_index must be a non-negative int, got {self.ignore_index!r}."
            )
        if 0 <= self.ignore_index < self.num_classes:
            raise UVMConfigError(
                f"ignore_index={self.ignore_index} cannot overlap [0, {self.num_classes})."
            )
        if (
            not isinstance(self.masks, torch.Tensor)
            or self.masks.dtype != torch.int64
            or self.masks.shape != (b, h, w)
        ):
            raise UVMShapeError(
                f"CollatedSegmentationBatch.masks must be int64 tensor of shape ({b}, {h}, {w})."
            )
        if not devices_match(self.masks.device, self.images.device):
            ensure_same_device(self.images.tensor, self.masks)
        with torch.no_grad():
            valid_entries = ((self.masks >= 0) & (self.masks < self.num_classes)) | (
                self.masks == self.ignore_index
            )
            if not bool(torch.all(valid_entries).item()):
                raise UVMDataValidationError(
                    "CollatedSegmentationBatch.masks contains values outside "
                    f"[0, {self.num_classes}) and ignore_index={self.ignore_index}."
                )
        if len(self.image_ids) != b:
            raise UVMShapeError("image_ids length must match batch_size.")
        _validate_valid_regions_and_mask(
            images=self.images,
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=self.valid_pixel_mask,
            context="CollatedSegmentationBatch",
        )
        with torch.no_grad():
            padded_mask = ~self.valid_pixel_mask
            if bool(torch.any(padded_mask).item()) and not bool(
                torch.all(self.masks[padded_mask] == self.ignore_index).item()
            ):
                raise UVMDataValidationError(
                    "CollatedSegmentationBatch padded mask regions must equal ignore_index."
                )

    def validate(self) -> None:
        self._validate_state()

    def __post_init__(self) -> None:
        self._validate_state()

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def device(self) -> torch.device:
        return self.images.device

    @property
    def has_padding(self) -> bool:
        canvas = self.images.spatial_size
        return any(
            orig != canvas or reg != (0, 0, canvas[1], canvas[0])
            for orig, reg in zip(self.original_sizes, self.valid_regions, strict=True)
        )

    @property
    def collation_config_hash(self) -> str:
        return self.collation_config.compute_hash()

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        self.validate()
        if self.num_classes != vocabulary.num_classes:
            raise UVMDataValidationError(
                f"CollatedSegmentationBatch num_classes={self.num_classes} mismatches "
                f"ClassVocabulary num_classes={vocabulary.num_classes}."
            )

    def to(self, device: str | torch.device | None) -> CollatedSegmentationBatch:
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return CollatedSegmentationBatch(
            images=self.images.to(target),
            masks=move_to_device(self.masks, target),
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=move_to_device(self.valid_pixel_mask, target),
            image_ids=self.image_ids,
            collation_config=self.collation_config,
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "images_state": _serialize_image_batch_state(self.images),
            "masks": self.masks,
            "num_classes": self.num_classes,
            "ignore_index": self.ignore_index,
            "original_sizes": self.original_sizes,
            "valid_regions": self.valid_regions,
            "valid_pixel_mask": self.valid_pixel_mask,
            "image_ids": self.image_ids,
            "collation_config": self.collation_config,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "images", _restore_image_batch_state(state["images_state"]))
        object.__setattr__(self, "masks", state["masks"])
        object.__setattr__(self, "num_classes", state["num_classes"])
        object.__setattr__(self, "ignore_index", state["ignore_index"])
        object.__setattr__(self, "original_sizes", state["original_sizes"])
        object.__setattr__(self, "valid_regions", state["valid_regions"])
        object.__setattr__(self, "valid_pixel_mask", state["valid_pixel_mask"])
        object.__setattr__(self, "image_ids", state["image_ids"])
        object.__setattr__(self, "collation_config", state["collation_config"])
        self._validate_state()


@dataclass(frozen=True)
class CollatedRegressionBatch:
    """Collated continuous regression batch with optional missing-target masking."""

    images: VisionImageBatch
    targets: torch.Tensor
    valid_target_mask: torch.Tensor
    original_sizes: tuple[tuple[int, int], ...]
    valid_regions: tuple[tuple[int, int, int, int], ...]
    valid_pixel_mask: torch.Tensor
    image_ids: tuple[str | int | None, ...]
    collation_config: VisionCollationConfig

    def _validate_state(self) -> None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError(
                f"images must be VisionImageBatch, got {type(self.images).__name__}."
            )
        self.images.validate()
        if not isinstance(self.collation_config, VisionCollationConfig):
            raise UVMConfigError("collation_config must be VisionCollationConfig.")
        b = self.images.batch_size
        if (
            not isinstance(self.targets, torch.Tensor)
            or self.targets.dtype != torch.float32
            or self.targets.ndim != 2
            or int(self.targets.shape[0]) != b
            or int(self.targets.shape[1]) < 1
        ):
            raise UVMShapeError(
                f"CollatedRegressionBatch.targets must be float32 tensor of shape ({b}, D>=1)."
            )
        if (
            not isinstance(self.valid_target_mask, torch.Tensor)
            or self.valid_target_mask.dtype != torch.bool
            or self.valid_target_mask.shape != self.targets.shape
        ):
            raise UVMShapeError(
                "CollatedRegressionBatch.valid_target_mask must be bool tensor matching targets."
            )
        if not devices_match(self.targets.device, self.images.device):
            ensure_same_device(self.images.tensor, self.targets)
        if not devices_match(self.valid_target_mask.device, self.images.device):
            ensure_same_device(self.images.tensor, self.valid_target_mask)
        with torch.no_grad():
            if bool(torch.any(self.valid_target_mask).item()) and not bool(
                torch.all(torch.isfinite(self.targets[self.valid_target_mask])).item()
            ):
                raise UVMDataValidationError(
                    "CollatedRegressionBatch.targets contains non-finite unmasked values."
                )
        if len(self.image_ids) != b:
            raise UVMShapeError("image_ids length must match batch_size.")
        _validate_valid_regions_and_mask(
            images=self.images,
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=self.valid_pixel_mask,
            context="CollatedRegressionBatch",
        )

    def validate(self) -> None:
        self._validate_state()

    def __post_init__(self) -> None:
        self._validate_state()

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def num_targets(self) -> int:
        return int(self.targets.shape[1])

    @property
    def device(self) -> torch.device:
        return self.images.device

    @property
    def has_padding(self) -> bool:
        canvas = self.images.spatial_size
        return any(
            orig != canvas or reg != (0, 0, canvas[1], canvas[0])
            for orig, reg in zip(self.original_sizes, self.valid_regions, strict=True)
        )

    @property
    def collation_config_hash(self) -> str:
        return self.collation_config.compute_hash()

    def to(self, device: str | torch.device | None) -> CollatedRegressionBatch:
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return CollatedRegressionBatch(
            images=self.images.to(target),
            targets=move_to_device(self.targets, target),
            valid_target_mask=move_to_device(self.valid_target_mask, target),
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=move_to_device(self.valid_pixel_mask, target),
            image_ids=self.image_ids,
            collation_config=self.collation_config,
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "images_state": _serialize_image_batch_state(self.images),
            "targets": self.targets,
            "valid_target_mask": self.valid_target_mask,
            "original_sizes": self.original_sizes,
            "valid_regions": self.valid_regions,
            "valid_pixel_mask": self.valid_pixel_mask,
            "image_ids": self.image_ids,
            "collation_config": self.collation_config,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "images", _restore_image_batch_state(state["images_state"]))
        object.__setattr__(self, "targets", state["targets"])
        object.__setattr__(self, "valid_target_mask", state["valid_target_mask"])
        object.__setattr__(self, "original_sizes", state["original_sizes"])
        object.__setattr__(self, "valid_regions", state["valid_regions"])
        object.__setattr__(self, "valid_pixel_mask", state["valid_pixel_mask"])
        object.__setattr__(self, "image_ids", state["image_ids"])
        object.__setattr__(self, "collation_config", state["collation_config"])
        self._validate_state()


@dataclass(frozen=True)
class CollatedCountingBatch:
    """Collated direct object-counting batch."""

    images: VisionImageBatch
    counts: torch.Tensor
    original_sizes: tuple[tuple[int, int], ...]
    valid_regions: tuple[tuple[int, int, int, int], ...]
    valid_pixel_mask: torch.Tensor
    image_ids: tuple[str | int | None, ...]
    collation_config: VisionCollationConfig

    def _validate_state(self) -> None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError(
                f"images must be VisionImageBatch, got {type(self.images).__name__}."
            )
        self.images.validate()
        if not isinstance(self.collation_config, VisionCollationConfig):
            raise UVMConfigError("collation_config must be VisionCollationConfig.")
        b = self.images.batch_size
        if (
            not isinstance(self.counts, torch.Tensor)
            or self.counts.dtype != torch.float32
            or self.counts.ndim != 1
            or int(self.counts.shape[0]) != b
        ):
            raise UVMShapeError(
                f"CollatedCountingBatch.counts must be float32 tensor of shape ({b},)."
            )
        if not devices_match(self.counts.device, self.images.device):
            ensure_same_device(self.images.tensor, self.counts)
        with torch.no_grad():
            if not bool(torch.all(torch.isfinite(self.counts)).item()) or bool(
                torch.any(self.counts < 0.0).item()
            ):
                raise UVMDataValidationError(
                    "CollatedCountingBatch.counts must contain finite values >= 0."
                )
        if len(self.image_ids) != b:
            raise UVMShapeError("image_ids length must match batch_size.")
        _validate_valid_regions_and_mask(
            images=self.images,
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=self.valid_pixel_mask,
            context="CollatedCountingBatch",
        )

    def validate(self) -> None:
        self._validate_state()

    def __post_init__(self) -> None:
        self._validate_state()

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def device(self) -> torch.device:
        return self.images.device

    @property
    def has_padding(self) -> bool:
        canvas = self.images.spatial_size
        return any(
            orig != canvas or reg != (0, 0, canvas[1], canvas[0])
            for orig, reg in zip(self.original_sizes, self.valid_regions, strict=True)
        )

    @property
    def collation_config_hash(self) -> str:
        return self.collation_config.compute_hash()

    def to(self, device: str | torch.device | None) -> CollatedCountingBatch:
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return CollatedCountingBatch(
            images=self.images.to(target),
            counts=move_to_device(self.counts, target),
            original_sizes=self.original_sizes,
            valid_regions=self.valid_regions,
            valid_pixel_mask=move_to_device(self.valid_pixel_mask, target),
            image_ids=self.image_ids,
            collation_config=self.collation_config,
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "images_state": _serialize_image_batch_state(self.images),
            "counts": self.counts,
            "original_sizes": self.original_sizes,
            "valid_regions": self.valid_regions,
            "valid_pixel_mask": self.valid_pixel_mask,
            "image_ids": self.image_ids,
            "collation_config": self.collation_config,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "images", _restore_image_batch_state(state["images_state"]))
        object.__setattr__(self, "counts", state["counts"])
        object.__setattr__(self, "original_sizes", state["original_sizes"])
        object.__setattr__(self, "valid_regions", state["valid_regions"])
        object.__setattr__(self, "valid_pixel_mask", state["valid_pixel_mask"])
        object.__setattr__(self, "image_ids", state["image_ids"])
        object.__setattr__(self, "collation_config", state["collation_config"])
        self._validate_state()


def collate_segmentation_samples(
    samples: Sequence[AdaptedSegmentationSample | _WorkerPayload],
    *,
    config: VisionCollationConfig | None = None,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> CollatedSegmentationBatch:
    """Collate segmentation samples into ``CollatedSegmentationBatch``."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise UVMConfigError(
            "samples must be a sequence of AdaptedSegmentationSample, "
            f"got {type(samples).__name__}."
        )
    if not samples:
        raise UVMDataValidationError("collate_segmentation_samples() requires >= 1 sample.")
    cfg = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    resolved_samples: list[AdaptedSegmentationSample] = []
    for idx, item in enumerate(samples):
        converted = reconstruct_worker_sample(item) if isinstance(item, _WorkerPayload) else item
        if not isinstance(converted, AdaptedSegmentationSample):
            raise UVMConfigError(
                f"Sample {idx} must be AdaptedSegmentationSample, got {type(converted).__name__}."
            )
        resolved_samples.append(converted)

    num_classes = resolved_samples[0].mask.num_classes
    ignore_index = resolved_samples[0].mask.ignore_index
    for idx, s in enumerate(resolved_samples[1:], start=1):
        if s.mask.num_classes != num_classes or s.mask.ignore_index != ignore_index:
            raise UVMDataValidationError(
                f"Segmentation sample {idx} mask metadata ({s.mask.num_classes}, "
                f"{s.mask.ignore_index}) mismatches sample 0 ({num_classes}, {ignore_index})."
            )

    img_batch, orig_sizes, regions, valid_mask = _collate_images(
        [s.image for s in resolved_samples], cfg=cfg
    )
    target_h, target_w = img_batch.spatial_size
    masks = torch.full(
        (len(resolved_samples), target_h, target_w),
        fill_value=ignore_index,
        dtype=torch.int64,
        device=img_batch.device,
    )
    for idx, s in enumerate(resolved_samples):
        mh, mw = s.mask.spatial_size
        masks[idx, :mh, :mw] = move_to_device(s.mask.tensor, img_batch.device)
    image_ids = tuple(s.image.metadata.get("image_id") for s in resolved_samples)
    return CollatedSegmentationBatch(
        images=img_batch,
        masks=masks,
        num_classes=num_classes,
        ignore_index=ignore_index,
        original_sizes=orig_sizes,
        valid_regions=regions,
        valid_pixel_mask=valid_mask,
        image_ids=image_ids,
        collation_config=cfg,
    )


def collate_regression_samples(
    samples: Sequence[AdaptedRegressionSample | _WorkerPayload],
    *,
    config: VisionCollationConfig | None = None,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> CollatedRegressionBatch:
    """Collate continuous regression samples into ``CollatedRegressionBatch``."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise UVMConfigError(
            "samples must be a sequence of AdaptedRegressionSample, "
            f"got {type(samples).__name__}."
        )
    if not samples:
        raise UVMDataValidationError("collate_regression_samples() requires >= 1 sample.")
    cfg = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    resolved_samples: list[AdaptedRegressionSample] = []
    for idx, item in enumerate(samples):
        converted = reconstruct_worker_sample(item) if isinstance(item, _WorkerPayload) else item
        if not isinstance(converted, AdaptedRegressionSample):
            raise UVMConfigError(
                f"Sample {idx} must be AdaptedRegressionSample, got {type(converted).__name__}."
            )
        resolved_samples.append(converted)

    num_targets = int(resolved_samples[0].targets.shape[0])
    for idx, s in enumerate(resolved_samples[1:], start=1):
        s_num = int(s.targets.shape[0])
        if s_num != num_targets:
            raise UVMShapeError(
                f"Regression sample {idx} num_targets={s_num} mismatches sample 0 "
                f"num_targets={num_targets}."
            )

    img_batch, orig_sizes, regions, valid_mask = _collate_images(
        [s.image for s in resolved_samples], cfg=cfg
    )
    target_rows = []
    mask_rows = []
    for s in resolved_samples:
        vm = (
            s.valid_mask
            if s.valid_mask is not None
            else torch.ones((num_targets,), dtype=torch.bool, device=s.targets.device)
        )
        t_clean = torch.where(
            vm,
            s.targets.to(dtype=torch.float32),
            torch.zeros_like(s.targets, dtype=torch.float32),
        )
        target_rows.append(move_to_device(t_clean, img_batch.device))
        mask_rows.append(move_to_device(vm.to(dtype=torch.bool), img_batch.device))
    targets = torch.stack(target_rows, dim=0)
    valid_target_mask = torch.stack(mask_rows, dim=0)
    image_ids = tuple(s.image.metadata.get("image_id") for s in resolved_samples)
    return CollatedRegressionBatch(
        images=img_batch,
        targets=targets,
        valid_target_mask=valid_target_mask,
        original_sizes=orig_sizes,
        valid_regions=regions,
        valid_pixel_mask=valid_mask,
        image_ids=image_ids,
        collation_config=cfg,
    )


def collate_counting_samples(
    samples: Sequence[AdaptedCountingSample | _WorkerPayload],
    *,
    config: VisionCollationConfig | None = None,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> CollatedCountingBatch:
    """Collate object-counting samples into ``CollatedCountingBatch``."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise UVMConfigError(
            "samples must be a sequence of AdaptedCountingSample, "
            f"got {type(samples).__name__}."
        )
    if not samples:
        raise UVMDataValidationError("collate_counting_samples() requires >= 1 sample.")
    cfg = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    resolved_samples: list[AdaptedCountingSample] = []
    for idx, item in enumerate(samples):
        converted = reconstruct_worker_sample(item) if isinstance(item, _WorkerPayload) else item
        if not isinstance(converted, AdaptedCountingSample):
            raise UVMConfigError(
                f"Sample {idx} must be AdaptedCountingSample, got {type(converted).__name__}."
            )
        resolved_samples.append(converted)

    img_batch, orig_sizes, regions, valid_mask = _collate_images(
        [s.image for s in resolved_samples], cfg=cfg
    )
    counts = torch.tensor(
        [s.count for s in resolved_samples], dtype=torch.float32, device=img_batch.device
    )
    image_ids = tuple(s.image.metadata.get("image_id") for s in resolved_samples)
    return CollatedCountingBatch(
        images=img_batch,
        counts=counts,
        original_sizes=orig_sizes,
        valid_regions=regions,
        valid_pixel_mask=valid_mask,
        image_ids=image_ids,
        collation_config=cfg,
    )


class _SegmentationCollateFn:
    def __init__(self, config: VisionCollationConfig) -> None:
        self._config = config

    def __call__(
        self, samples: Sequence[AdaptedSegmentationSample | _WorkerPayload]
    ) -> CollatedSegmentationBatch:
        return collate_segmentation_samples(samples, config=self._config)


class _RegressionCollateFn:
    def __init__(self, config: VisionCollationConfig) -> None:
        self._config = config

    def __call__(
        self, samples: Sequence[AdaptedRegressionSample | _WorkerPayload]
    ) -> CollatedRegressionBatch:
        return collate_regression_samples(samples, config=self._config)


class _CountingCollateFn:
    def __init__(self, config: VisionCollationConfig) -> None:
        self._config = config

    def __call__(
        self, samples: Sequence[AdaptedCountingSample | _WorkerPayload]
    ) -> CollatedCountingBatch:
        return collate_counting_samples(samples, config=self._config)


def make_segmentation_collate_fn(
    config: VisionCollationConfig | None = None,
    *,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> Callable[
    [Sequence[AdaptedSegmentationSample | _WorkerPayload]], CollatedSegmentationBatch
]:
    """Build a picklable segmentation collate callable bound to ``VisionCollationConfig``."""
    resolved = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    return _SegmentationCollateFn(resolved)


def make_regression_collate_fn(
    config: VisionCollationConfig | None = None,
    *,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> Callable[
    [Sequence[AdaptedRegressionSample | _WorkerPayload]], CollatedRegressionBatch
]:
    """Build a picklable regression collate callable bound to ``VisionCollationConfig``."""
    resolved = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    return _RegressionCollateFn(resolved)


def make_counting_collate_fn(
    config: VisionCollationConfig | None = None,
    *,
    input_spec: VisionInputSpec | None = None,
    pad_to_max: bool = False,
    pad_to_divisible: int | None = None,
    pad_value: float = 0.0,
    pad_placement: PadPlacement = "top_left",
) -> Callable[
    [Sequence[AdaptedCountingSample | _WorkerPayload]], CollatedCountingBatch
]:
    """Build a picklable counting collate callable bound to ``VisionCollationConfig``."""
    resolved = _resolve_collation_config(
        config=config,
        input_spec=input_spec,
        pad_to_max=pad_to_max,
        pad_to_divisible=pad_to_divisible,
        pad_value=pad_value,
        pad_placement=pad_placement,
    )
    return _CountingCollateFn(resolved)


__all__ = [
    "CollatedClassificationBatch",
    "CollatedCountingBatch",
    "CollatedDetectionBatch",
    "CollatedRegressionBatch",
    "CollatedSegmentationBatch",
    "PadPlacement",
    "VisionCollationConfig",
    "collate_classification_samples",
    "collate_counting_samples",
    "collate_detection_samples",
    "collate_regression_samples",
    "collate_segmentation_samples",
    "make_classification_collate_fn",
    "make_counting_collate_fn",
    "make_detection_collate_fn",
    "make_regression_collate_fn",
    "make_segmentation_collate_fn",
]
