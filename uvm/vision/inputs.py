"""Validated vision image tensor and batch representations (``NCHW``, ``NHWC``, ``CHW``, ``HWC``).

Purpose:
    Provide explicit, fail-loud image tensor containers for unbatched (``CHW`` / ``HWC``)
    and batched (``NCHW`` / ``NHWC``) vision inputs with explicit layout conversion,
    channel semantics, pixel-range policies, normalization/denormalization, and clear
    non-cloning tensor ownership with ``validate()`` and ``clone()``.

Public Interfaces:
    - ``VisionImage``
    - ``VisionImageBatch``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``typing``, ``torch``, ``uvm.core.*``,
    ``uvm.vision.core``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from uvm.core.device import devices_match, move_to_device, normalize_device, resolve_device
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.core.schema import freeze_mapping
from uvm.core.validation import assert_finite
from uvm.vision.core import (
    BATCHED_IMAGE_LAYOUTS,
    SUPPORTED_FLOAT_DTYPES,
    UNBATCHED_IMAGE_LAYOUTS,
    UNNORMALIZED_FLOAT_BOUNDS,
    ChannelSemantics,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionInputSpec,
    empty_metadata,
    extract_layout_dims,
    resolve_metadata_arg,
    validate_image_tensor,
)


def _normalization_view_shape(layout: ImageLayout) -> tuple[int, ...]:
    if layout == ImageLayout.NCHW:
        return (1, -1, 1, 1)
    if layout == ImageLayout.NHWC:
        return (1, 1, 1, -1)
    if layout == ImageLayout.CHW:
        return (-1, 1, 1)
    return (1, 1, -1)  # ImageLayout.HWC


def _apply_to_float_0_1(
    tensor: torch.Tensor,
    *,
    policy: PixelRangePolicy,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMConfigError(
            f"Target dtype must be one of {[str(dt) for dt in SUPPORTED_FLOAT_DTYPES]}, "
            f"got {dtype}."
        )
    if policy in (PixelRangePolicy.UINT8_0_255, PixelRangePolicy.FLOAT_0_255):
        return tensor.to(dtype) / 255.0
    if policy == PixelRangePolicy.FLOAT_0_1:
        return tensor.to(dtype) if tensor.dtype != dtype else tensor
    if policy == PixelRangePolicy.FLOAT_MINUS_1_1:
        return (tensor.to(dtype) + 1.0) * 0.5
    raise UVMConfigError(
        "Cannot rescale a NORMALIZED_FLOAT image to float_0_1 directly; call denormalize() first."
    )


def _apply_normalization(
    tensor: torch.Tensor,
    *,
    layout: ImageLayout,
    num_channels: int,
    policy: PixelRangePolicy,
    normalization: ImageNormalization,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    if not isinstance(normalization, ImageNormalization):
        raise UVMConfigError(
            f"normalization must be ImageNormalization, got {type(normalization).__name__}."
        )
    if policy != normalization.source_range:
        raise UVMConfigError(
            "Cannot apply normalization expecting "
            f"source_range={normalization.source_range.value!r} "
            f"to image with range_policy={policy.value!r}."
        )
    normalization.validate_channels(num_channels)
    target_dtype = tensor.dtype if dtype is None else dtype
    if target_dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMConfigError(
            f"Normalized image dtype must be floating-point, got {target_dtype}."
        )
    view_shape = _normalization_view_shape(layout)
    mean_t = torch.tensor(normalization.mean, dtype=target_dtype, device=tensor.device).view(
        view_shape
    )
    std_t = torch.tensor(normalization.std, dtype=target_dtype, device=tensor.device).view(
        view_shape
    )
    work = tensor if tensor.dtype == target_dtype else tensor.to(target_dtype)
    return (work - mean_t) / std_t


def _denormalization_tolerance(
    dtype: torch.dtype,
    low: float,
    high: float,
    quantized_mean: Sequence[float],
) -> float:
    """Return a bounded IEEE-754 same-dtype affine round-trip tolerance.

    Models forward-then-inverse affine rounding ``fl(fl(fl(x - m) / s) * s + m)``
    under IEEE-754 gradual underflow when arithmetic stays finite and the normalized
    quotient ``fl(fl(x - m) / s)`` is normal. Subnormal multiplication and final
    addition rounding are covered by ``2 * eps * tiny``; subnormal division results,
    flush-to-zero environments, and cross-precision externally cast inputs are outside
    the guarantee. Endpoint distance is capped at ``high - low`` so extreme means
    cannot loosen validation.
    """
    finfo = torch.finfo(dtype)
    eps = float(finfo.eps)
    u = 0.5 * eps
    c_u = u * (3.0 + u * (6.0 + u * (4.0 + u)))
    eta = eps * float(finfo.tiny)
    max_x = max(abs(low), abs(high))
    scale = max(max_x, 1.0)
    raw_max_diff = max(
        max(abs(low - mean_val), abs(high - mean_val))
        for mean_val in quantized_mean
    )
    bounded_diff = min(raw_max_diff, high - low)
    bound = c_u * bounded_diff + u * max_x + 2.0 * eta
    return max(bound, eps * scale)


def _apply_denormalization(
    tensor: torch.Tensor,
    *,
    layout: ImageLayout,
    policy: PixelRangePolicy,
    normalization: ImageNormalization | None,
    clamp_to_source_range: bool,
) -> tuple[torch.Tensor, PixelRangePolicy]:
    if policy != PixelRangePolicy.NORMALIZED_FLOAT or normalization is None:
        raise UVMConfigError("denormalize() requires range_policy='normalized_float'.")
    if not isinstance(clamp_to_source_range, bool):
        raise UVMConfigError(
            f"clamp_to_source_range must be a bool, got {type(clamp_to_source_range).__name__}."
        )
    view_shape = _normalization_view_shape(layout)
    mean_t = torch.tensor(normalization.mean, dtype=tensor.dtype, device=tensor.device).view(
        view_shape
    )
    std_t = torch.tensor(normalization.std, dtype=tensor.dtype, device=tensor.device).view(
        view_shape
    )
    assert_finite(mean_t, name="denormalize.mean")
    assert_finite(std_t, name="denormalize.std")
    restored = tensor * std_t + mean_t
    assert_finite(restored, name="denormalize.restored")
    low, high = UNNORMALIZED_FLOAT_BOUNDS[normalization.source_range]
    with torch.no_grad():
        min_val = float(restored.min().item())
        max_val = float(restored.max().item())
        quantized_mean = [float(v) for v in mean_t.flatten().tolist()]
    if clamp_to_source_range:
        fp_eps = _denormalization_tolerance(tensor.dtype, low, high, quantized_mean)
        if min_val < low - fp_eps or max_val > high + fp_eps:
            raise UVMDataValidationError(
                f"Denormalized values [{min_val:.6g}, {max_val:.6g}] exceed "
                f"source_range={normalization.source_range.value!r} bounds [{low}, {high}]."
            )
        restored = restored.clamp(min=low, max=high)
    elif min_val < low or max_val > high:
        raise UVMDataValidationError(
            f"Denormalized values [{min_val:.6g}, {max_val:.6g}] fall outside strict "
            f"source_range={normalization.source_range.value!r} bounds [{low}, {high}] "
            "with clamp_to_source_range=False; set clamp_to_source_range=True to clamp "
            "small floating-point rounding drift."
        )
    return restored, normalization.source_range


@dataclass(frozen=True)
class VisionImage:
    """Validated unbatched single-image view in explicit ``CHW`` or ``HWC`` layout.

    Ownership & Mutability Contract:
        ``VisionImage`` retains a direct reference to ``tensor`` without cloning to
        avoid redundant copies and to preserve active ``torch.autograd`` graphs.
        Dataclass attributes and ``metadata`` are frozen, whereas PyTorch tensor
        storage remains mutable in-place; callers must avoid mutating wrapped buffers
        or call ``clone()`` when storage isolation is needed. Call ``validate()`` to
        re-verify invariants on a shared tensor.
    """

    tensor: torch.Tensor
    channel_semantics: ChannelSemantics
    range_policy: PixelRangePolicy
    layout: ImageLayout = ImageLayout.CHW
    normalization: ImageNormalization | None = None
    metadata: Mapping[str, Any] = field(default_factory=empty_metadata)

    def _validate_and_parse(
        self,
    ) -> tuple[ImageLayout, ChannelSemantics, PixelRangePolicy]:
        parsed_layout, parsed_semantics, parsed_policy, _, _, _, _, _ = validate_image_tensor(
            self.tensor,
            allowed_layouts=UNBATCHED_IMAGE_LAYOUTS,
            layout=self.layout,
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            normalization=self.normalization,
            label="VisionImage.tensor",
        )
        return parsed_layout, parsed_semantics, parsed_policy

    def validate(self) -> None:
        """Re-verify rank, layout, channel, range, dtype, and finiteness invariants."""
        self._validate_and_parse()

    def __post_init__(self) -> None:
        parsed_layout, parsed_semantics, parsed_policy = self._validate_and_parse()
        frozen_meta = freeze_mapping(self.metadata, "VisionImage.metadata")
        object.__setattr__(self, "layout", parsed_layout)
        object.__setattr__(self, "channel_semantics", parsed_semantics)
        object.__setattr__(self, "range_policy", parsed_policy)
        object.__setattr__(self, "metadata", frozen_meta)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.tensor.shape[0]), int(self.tensor.shape[1]), int(self.tensor.shape[2]))

    @property
    def channels(self) -> int:
        _, c, _, _ = extract_layout_dims(self.shape, self.layout, label="VisionImage.tensor")
        return c

    @property
    def height(self) -> int:
        _, _, h, _ = extract_layout_dims(self.shape, self.layout, label="VisionImage.tensor")
        return h

    @property
    def width(self) -> int:
        _, _, _, w = extract_layout_dims(self.shape, self.layout, label="VisionImage.tensor")
        return w

    @property
    def spatial_size(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    @property
    def device(self) -> torch.device:
        return normalize_device(self.tensor.device)

    def clone(self) -> VisionImage:
        """Return an isolated ``VisionImage`` backed by ``self.tensor.clone()``."""
        self.validate()
        return VisionImage(
            tensor=self.tensor.clone(),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=self.layout,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def to(self, device: str | torch.device | None) -> VisionImage:
        """Return a ``VisionImage`` transferred cleanly to canonical ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return VisionImage(
            tensor=move_to_device(self.tensor, target),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=self.layout,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def to_chw(self) -> VisionImage:
        """Convert explicitly to ``ImageLayout.CHW`` (preserving device and autograd)."""
        self.validate()
        if self.layout == ImageLayout.CHW:
            return self
        return VisionImage(
            tensor=self.tensor.permute(2, 0, 1),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=ImageLayout.CHW,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def to_hwc(self) -> VisionImage:
        """Convert explicitly to ``ImageLayout.HWC`` (preserving device and autograd)."""
        self.validate()
        if self.layout == ImageLayout.HWC:
            return self
        return VisionImage(
            tensor=self.tensor.permute(1, 2, 0),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=ImageLayout.HWC,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def to_float_0_1(self, *, dtype: torch.dtype = torch.float32) -> VisionImage:
        """Explicitly rescale pixels into ``float_0_1`` representation."""
        self.validate()
        scaled = _apply_to_float_0_1(self.tensor, policy=self.range_policy, dtype=dtype)
        return VisionImage(
            tensor=scaled,
            channel_semantics=self.channel_semantics,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout=self.layout,
            normalization=None,
            metadata=self.metadata,
        )

    def normalize(
        self,
        normalization: ImageNormalization,
        *,
        dtype: torch.dtype | None = None,
    ) -> VisionImage:
        """Apply explicit affine per-channel normalization to produce ``NORMALIZED_FLOAT``."""
        self.validate()
        norm_tensor = _apply_normalization(
            self.tensor,
            layout=self.layout,
            num_channels=self.channels,
            policy=self.range_policy,
            normalization=normalization,
            dtype=dtype,
        )
        return VisionImage(
            tensor=norm_tensor,
            channel_semantics=self.channel_semantics,
            range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
            layout=self.layout,
            normalization=normalization,
            metadata=self.metadata,
        )

    def denormalize(self, *, clamp_to_source_range: bool = True) -> VisionImage:
        """Invert affine normalization back to ``normalization.source_range``.

        When ``clamp_to_source_range=True``, bounded same-dtype IEEE-754 round-trip
        drift (under finite arithmetic and gradual underflow with a normal normalized
        quotient) is clamped to ``source_range``, while larger excursions fail.
        When ``clamp_to_source_range=False``, no clamping is applied and any value outside
        ``normalization.source_range`` raises ``UVMDataValidationError``.
        """
        self.validate()
        restored, target_policy = _apply_denormalization(
            self.tensor,
            layout=self.layout,
            policy=self.range_policy,
            normalization=self.normalization,
            clamp_to_source_range=clamp_to_source_range,
        )
        return VisionImage(
            tensor=restored,
            channel_semantics=self.channel_semantics,
            range_policy=target_policy,
            layout=self.layout,
            normalization=None,
            metadata=self.metadata,
        )

    def to_batch(self) -> VisionImageBatch:
        """Promote this unbatched image into a size-1 batch preserving channel ordering."""
        self.validate()
        target_layout = (
            ImageLayout.NCHW if self.layout == ImageLayout.CHW else ImageLayout.NHWC
        )
        return VisionImageBatch(
            tensor=self.tensor.unsqueeze(0),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=target_layout,
            normalization=self.normalization,
            metadata=self.metadata,
        )


@dataclass(frozen=True)
class VisionImageBatch:
    """Validated batched image view in explicit ``NCHW`` or ``NHWC`` layout.

    Ownership & Mutability Contract:
        ``VisionImageBatch`` retains a direct reference to ``tensor`` without cloning
        to avoid redundant copies and to preserve active ``torch.autograd`` graphs.
        Dataclass attributes and ``metadata`` are frozen, whereas PyTorch tensor
        storage remains mutable in-place; callers must avoid mutating wrapped buffers
        or call ``clone()`` when storage isolation is needed. Call ``validate()`` to
        re-verify invariants on a shared tensor.
    """

    tensor: torch.Tensor
    channel_semantics: ChannelSemantics
    range_policy: PixelRangePolicy
    layout: ImageLayout = ImageLayout.NCHW
    normalization: ImageNormalization | None = None
    metadata: Mapping[str, Any] = field(default_factory=empty_metadata)

    def _validate_and_parse(
        self,
    ) -> tuple[ImageLayout, ChannelSemantics, PixelRangePolicy]:
        parsed_layout, parsed_semantics, parsed_policy, _, _, _, _, _ = validate_image_tensor(
            self.tensor,
            allowed_layouts=BATCHED_IMAGE_LAYOUTS,
            layout=self.layout,
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            normalization=self.normalization,
            label="VisionImageBatch.tensor",
        )
        return parsed_layout, parsed_semantics, parsed_policy

    def validate(self) -> None:
        """Re-verify rank, layout, channel, range, dtype, and finiteness invariants."""
        self._validate_and_parse()

    def __post_init__(self) -> None:
        parsed_layout, parsed_semantics, parsed_policy = self._validate_and_parse()
        frozen_meta = freeze_mapping(self.metadata, "VisionImageBatch.metadata")
        object.__setattr__(self, "layout", parsed_layout)
        object.__setattr__(self, "channel_semantics", parsed_semantics)
        object.__setattr__(self, "range_policy", parsed_policy)
        object.__setattr__(self, "metadata", frozen_meta)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (
            int(self.tensor.shape[0]),
            int(self.tensor.shape[1]),
            int(self.tensor.shape[2]),
            int(self.tensor.shape[3]),
        )

    @property
    def batch_size(self) -> int:
        return int(self.tensor.shape[0])

    @property
    def channels(self) -> int:
        _, c, _, _ = extract_layout_dims(self.shape, self.layout, label="VisionImageBatch.tensor")
        return c

    @property
    def height(self) -> int:
        _, _, h, _ = extract_layout_dims(self.shape, self.layout, label="VisionImageBatch.tensor")
        return h

    @property
    def width(self) -> int:
        _, _, _, w = extract_layout_dims(self.shape, self.layout, label="VisionImageBatch.tensor")
        return w

    @property
    def spatial_size(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    @property
    def device(self) -> torch.device:
        return normalize_device(self.tensor.device)

    def __len__(self) -> int:
        return self.batch_size

    def clone(self) -> VisionImageBatch:
        """Return an isolated ``VisionImageBatch`` backed by ``self.tensor.clone()``."""
        self.validate()
        return VisionImageBatch(
            tensor=self.tensor.clone(),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=self.layout,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def input_spec(
        self,
        *,
        include_spatial_size: bool = False,
        size_divisibility: int | None = None,
    ) -> VisionInputSpec:
        """Derive an immutable ``VisionInputSpec`` matching this batch's tensor contract."""
        self.validate()
        return VisionInputSpec(
            channel_semantics=self.channel_semantics,
            num_channels=self.channels,
            range_policy=self.range_policy,
            layout=self.layout,
            normalization=self.normalization,
            expected_height=self.height if include_spatial_size else None,
            expected_width=self.width if include_spatial_size else None,
            size_divisibility=size_divisibility,
        )

    def to(self, device: str | torch.device | None) -> VisionImageBatch:
        """Return a ``VisionImageBatch`` transferred cleanly to canonical ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return VisionImageBatch(
            tensor=move_to_device(self.tensor, target),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=self.layout,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def to_nchw(self) -> VisionImageBatch:
        """Convert explicitly to ``ImageLayout.NCHW`` (preserving device and autograd)."""
        self.validate()
        if self.layout == ImageLayout.NCHW:
            return self
        return VisionImageBatch(
            tensor=self.tensor.permute(0, 3, 1, 2),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=ImageLayout.NCHW,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def to_nhwc(self) -> VisionImageBatch:
        """Convert explicitly to ``ImageLayout.NHWC`` (preserving device and autograd)."""
        self.validate()
        if self.layout == ImageLayout.NHWC:
            return self
        return VisionImageBatch(
            tensor=self.tensor.permute(0, 2, 3, 1),
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=ImageLayout.NHWC,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def to_float_0_1(self, *, dtype: torch.dtype = torch.float32) -> VisionImageBatch:
        """Explicitly rescale pixels into ``float_0_1`` representation."""
        self.validate()
        scaled = _apply_to_float_0_1(self.tensor, policy=self.range_policy, dtype=dtype)
        return VisionImageBatch(
            tensor=scaled,
            channel_semantics=self.channel_semantics,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout=self.layout,
            normalization=None,
            metadata=self.metadata,
        )

    def normalize(
        self,
        normalization: ImageNormalization,
        *,
        dtype: torch.dtype | None = None,
    ) -> VisionImageBatch:
        """Apply explicit affine per-channel normalization to produce ``NORMALIZED_FLOAT``."""
        self.validate()
        norm_tensor = _apply_normalization(
            self.tensor,
            layout=self.layout,
            num_channels=self.channels,
            policy=self.range_policy,
            normalization=normalization,
            dtype=dtype,
        )
        return VisionImageBatch(
            tensor=norm_tensor,
            channel_semantics=self.channel_semantics,
            range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
            layout=self.layout,
            normalization=normalization,
            metadata=self.metadata,
        )

    def denormalize(self, *, clamp_to_source_range: bool = True) -> VisionImageBatch:
        """Invert affine normalization back to ``normalization.source_range``.

        When ``clamp_to_source_range=True``, bounded same-dtype IEEE-754 round-trip
        drift (under finite arithmetic and gradual underflow with a normal normalized
        quotient) is clamped to ``source_range``, while larger excursions fail.
        When ``clamp_to_source_range=False``, no clamping is applied and any value outside
        ``normalization.source_range`` raises ``UVMDataValidationError``.
        """
        self.validate()
        restored, target_policy = _apply_denormalization(
            self.tensor,
            layout=self.layout,
            policy=self.range_policy,
            normalization=self.normalization,
            clamp_to_source_range=clamp_to_source_range,
        )
        return VisionImageBatch(
            tensor=restored,
            channel_semantics=self.channel_semantics,
            range_policy=target_policy,
            layout=self.layout,
            normalization=None,
            metadata=self.metadata,
        )

    def get_image(self, index: int) -> VisionImage:
        """Extract item ``index`` as a validated unbatched ``VisionImage``."""
        self.validate()
        if isinstance(index, bool) or not isinstance(index, int):
            raise UVMConfigError(f"Batch index must be an int, got {index!r}.")
        if index < -self.batch_size or index >= self.batch_size:
            raise UVMConfigError(
                f"Batch index {index} out of range for batch_size={self.batch_size}."
            )
        sample_layout = ImageLayout.CHW if self.layout == ImageLayout.NCHW else ImageLayout.HWC
        return VisionImage(
            tensor=self.tensor[index],
            channel_semantics=self.channel_semantics,
            range_policy=self.range_policy,
            layout=sample_layout,
            normalization=self.normalization,
            metadata=self.metadata,
        )

    def unbind_images(self) -> tuple[VisionImage, ...]:
        """Split this batch into a tuple of validated ``VisionImage`` objects."""
        self.validate()
        return tuple(self.get_image(idx) for idx in range(self.batch_size))

    @classmethod
    def from_images(
        cls,
        images: Sequence[VisionImage],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> VisionImageBatch:
        """Collate a non-empty sequence of matching ``VisionImage`` samples into a batch."""
        if isinstance(images, (str, bytes)) or not isinstance(images, Sequence):
            raise UVMConfigError(
                f"VisionImageBatch.from_images expects a Sequence[VisionImage], "
                f"got {type(images).__name__}."
            )
        if len(images) == 0:
            raise UVMDataValidationError(
                "VisionImageBatch.from_images requires at least one VisionImage."
            )
        first = images[0]
        if not isinstance(first, VisionImage):
            raise UVMConfigError(
                f"VisionImageBatch.from_images[0] must be VisionImage, got {type(first).__name__}."
            )
        first.validate()
        for idx, img in enumerate(images[1:], start=1):
            if not isinstance(img, VisionImage):
                raise UVMConfigError(
                    f"VisionImageBatch.from_images[{idx}] must be VisionImage, "
                    f"got {type(img).__name__}."
                )
            img.validate()
            if img.layout != first.layout:
                raise UVMShapeError(
                    f"Image {idx} layout {img.layout.value!r} mismatches image 0 "
                    f"{first.layout.value!r}; convert layouts explicitly before collation."
                )
            if img.channel_semantics != first.channel_semantics or img.channels != first.channels:
                raise UVMShapeError(
                    f"Image {idx} channel contract ({img.channel_semantics.value}, "
                    f"C={img.channels}) mismatches image 0 ({first.channel_semantics.value}, "
                    f"C={first.channels})."
                )
            if img.spatial_size != first.spatial_size:
                raise UVMShapeError(
                    f"Image {idx} spatial_size {img.spatial_size} mismatches image 0 "
                    f"{first.spatial_size}; spatial alignment/padding must be explicit."
                )
            if img.range_policy != first.range_policy or img.normalization != first.normalization:
                raise UVMDataValidationError(
                    f"Image {idx} range_policy/normalization mismatches image 0."
                )
            if img.dtype != first.dtype:
                raise UVMDataValidationError(
                    f"Image {idx} dtype {img.dtype} mismatches image 0 dtype {first.dtype}."
                )
            if not devices_match(img.device, first.device):
                raise UVMDataValidationError(
                    f"Image {idx} device {img.device} mismatches image 0 device {first.device}."
                )

        batch_layout = ImageLayout.NCHW if first.layout == ImageLayout.CHW else ImageLayout.NHWC
        stacked = torch.stack([img.tensor for img in images], dim=0)
        return cls(
            tensor=stacked,
            channel_semantics=first.channel_semantics,
            range_policy=first.range_policy,
            layout=batch_layout,
            normalization=first.normalization,
            metadata=resolve_metadata_arg(metadata),
        )
