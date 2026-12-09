"""Vision Core: shared enumerations, dtypes, specifications, and validation contracts.

Purpose:
    Provide the dependency-free leaf foundation for ``uvm.vision``: enumerations,
    supported tensor dtypes, ``ImageNormalization``, ``VisionInputSpec``, and shared
    fail-loud validation helpers used consistently by vision inputs, annotations,
    adapters, and tasks without duplicate validation code.

Public Interfaces:
    - ``ImageLayout``, ``BATCHED_IMAGE_LAYOUTS``, ``UNBATCHED_IMAGE_LAYOUTS``
    - ``ChannelSemantics``, ``PixelRangePolicy``
    - ``BoxFormat``, ``CoordinateSystem``
    - ``SUPPORTED_FLOAT_DTYPES``, ``SUPPORTED_IMAGE_DTYPES``, ``SUPPORTED_LABEL_DTYPES``
    - ``ImageNormalization``, ``VisionInputSpec``
    - ``VisionBatchProtocol``, ``validate_image_size``, ``validate_strided_tensor``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``enum``, ``types``, ``typing``,
    ``torch``, ``uvm.core.*``. Never imports higher ``uvm.vision.*`` or ``uvm.tasks.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import torch

from uvm.core.device import normalize_device
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.core.schema import (
    unfreeze_to_json,
    validate_finite_float,
    validate_positive_int,
)
from uvm.core.specs import PreprocessingSpec
from uvm.core.validation import assert_finite


class ImageLayout(StrEnum):
    """Explicit image tensor dimension ordering."""

    NCHW = "NCHW"
    NHWC = "NHWC"
    CHW = "CHW"
    HWC = "HWC"


BATCHED_IMAGE_LAYOUTS: tuple[ImageLayout, ...] = (ImageLayout.NCHW, ImageLayout.NHWC)
UNBATCHED_IMAGE_LAYOUTS: tuple[ImageLayout, ...] = (ImageLayout.CHW, ImageLayout.HWC)


class ChannelSemantics(StrEnum):
    """Explicit interpretation of image channels."""

    GRAYSCALE = "grayscale"
    RGB = "rgb"
    BGR = "bgr"
    RGBA = "rgba"
    MULTISPECTRAL = "multispectral"


class PixelRangePolicy(StrEnum):
    """Explicit pixel intensity scale and normalization state."""

    UINT8_0_255 = "uint8_0_255"
    FLOAT_0_1 = "float_0_1"
    FLOAT_MINUS_1_1 = "float_minus_1_1"
    FLOAT_0_255 = "float_0_255"
    NORMALIZED_FLOAT = "normalized_float"


class BoxFormat(StrEnum):
    """Supported 2D bounding-box parameterizations."""

    XYXY = "xyxy"
    XYWH = "xywh"
    CXCYWH = "cxcywh"


class CoordinateSystem(StrEnum):
    """Explicit bounding-box coordinate frame."""

    ABSOLUTE = "absolute"
    NORMALIZED = "normalized"


SUPPORTED_FLOAT_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float64,
    torch.float16,
    torch.bfloat16,
)
SUPPORTED_IMAGE_DTYPES: tuple[torch.dtype, ...] = (torch.uint8, *SUPPORTED_FLOAT_DTYPES)
SUPPORTED_LABEL_DTYPES: tuple[torch.dtype, ...] = (
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
)

DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "torch.float32": torch.float32,
    "float32": torch.float32,
    "torch.float64": torch.float64,
    "float64": torch.float64,
    "torch.float16": torch.float16,
    "float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

UNNORMALIZED_FLOAT_BOUNDS: dict[PixelRangePolicy, tuple[float, float]] = {
    PixelRangePolicy.FLOAT_0_1: (0.0, 1.0),
    PixelRangePolicy.FLOAT_MINUS_1_1: (-1.0, 1.0),
    PixelRangePolicy.FLOAT_0_255: (0.0, 255.0),
}

VISION_PREPROCESSING_SPEC_NAME: str = "uvm_vision_input"
SUPPORTED_VISION_PREPROCESSING_VERSIONS: tuple[int, ...] = (1,)


def _validate_vision_preprocessing_version(version: Any, *, context: str) -> int:
    """Require an exact ``int`` matching ``SUPPORTED_VISION_PREPROCESSING_VERSIONS``."""
    if type(version) is not int or version not in SUPPORTED_VISION_PREPROCESSING_VERSIONS:
        raise UVMConfigError(
            f"Unsupported {context} version {version!r} (type={type(version).__name__}); "
            f"expected exact int in {SUPPORTED_VISION_PREPROCESSING_VERSIONS}."
        )
    return version

_SEMANTIC_FIXED_CHANNELS: dict[ChannelSemantics, int] = {
    ChannelSemantics.GRAYSCALE: 1,
    ChannelSemantics.RGB: 3,
    ChannelSemantics.BGR: 3,
    ChannelSemantics.RGBA: 4,
}


def empty_metadata() -> Mapping[str, Any]:
    """Return an explicitly typed empty immutable metadata mapping."""
    empty: dict[str, Any] = {}
    return MappingProxyType(empty)


def resolve_metadata_arg(metadata: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return ``empty_metadata()`` when ``metadata is None``, else preserve for validation."""
    return empty_metadata() if metadata is None else metadata


def parse_layout(
    value: ImageLayout | str,
    *,
    allowed: tuple[ImageLayout, ...] | None = None,
) -> ImageLayout:
    """Parse and validate an explicit ``ImageLayout`` member."""
    if isinstance(value, ImageLayout):
        parsed = value
    elif isinstance(value, str):
        normalized = value.strip().upper()
        try:
            parsed = ImageLayout(normalized)
        except ValueError as exc:
            raise UVMConfigError(
                f"Unsupported ImageLayout {value!r}; expected one of "
                f"{[m.value for m in ImageLayout]}."
            ) from exc
    else:
        raise UVMConfigError(f"layout must be ImageLayout or str, got {type(value).__name__}.")
    if allowed is not None and parsed not in allowed:
        raise UVMShapeError(
            f"Unsupported layout {parsed.value!r}; expected one of {[m.value for m in allowed]}."
        )
    return parsed


def parse_channel_semantics(value: ChannelSemantics | str) -> ChannelSemantics:
    """Parse and validate ``ChannelSemantics``."""
    if isinstance(value, ChannelSemantics):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return ChannelSemantics(normalized)
        except ValueError as exc:
            raise UVMConfigError(
                f"Unsupported ChannelSemantics {value!r}; expected one of "
                f"{[m.value for m in ChannelSemantics]}."
            ) from exc
    raise UVMConfigError(
        f"channel_semantics must be ChannelSemantics or str, got {type(value).__name__}."
    )


def parse_range_policy(value: PixelRangePolicy | str) -> PixelRangePolicy:
    """Parse and validate ``PixelRangePolicy``."""
    if isinstance(value, PixelRangePolicy):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return PixelRangePolicy(normalized)
        except ValueError as exc:
            raise UVMConfigError(
                f"Unsupported PixelRangePolicy {value!r}; expected one of "
                f"{[m.value for m in PixelRangePolicy]}."
            ) from exc
    raise UVMConfigError(
        f"range_policy must be PixelRangePolicy or str, got {type(value).__name__}."
    )


def parse_box_format(value: BoxFormat | str) -> BoxFormat:
    """Parse and validate ``BoxFormat``."""
    if isinstance(value, BoxFormat):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return BoxFormat(normalized)
        except ValueError as exc:
            raise UVMConfigError(
                f"Unsupported BoxFormat {value!r}; expected one of "
                f"{[m.value for m in BoxFormat]}."
            ) from exc
    raise UVMConfigError(f"box_format must be BoxFormat or str, got {type(value).__name__}.")


def parse_coordinate_system(value: CoordinateSystem | str) -> CoordinateSystem:
    """Parse and validate ``CoordinateSystem``."""
    if isinstance(value, CoordinateSystem):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return CoordinateSystem(normalized)
        except ValueError as exc:
            raise UVMConfigError(
                f"Unsupported CoordinateSystem {value!r}; expected one of "
                f"{[m.value for m in CoordinateSystem]}."
            ) from exc
    raise UVMConfigError(
        f"coordinate_system must be CoordinateSystem or str, got {type(value).__name__}."
    )


def validate_image_size(image_size: tuple[int, int]) -> tuple[int, int]:
    """Validate and normalize ``(height, width)`` into a pair of positive integers."""
    if (
        isinstance(image_size, (str, bytes))
        or not isinstance(image_size, Sequence)
        or len(image_size) != 2
    ):
        raise UVMConfigError(
            f"image_size must be a 2-tuple (height, width), got {image_size!r}."
        )
    h = validate_positive_int(image_size[0], "image_size[0] (height)")
    w = validate_positive_int(image_size[1], "image_size[1] (width)")
    return (h, w)


def validate_channel_count(semantics: ChannelSemantics, num_channels: int, label: str) -> int:
    """Validate positive channel count against declared ``ChannelSemantics``."""
    c = validate_positive_int(num_channels, label)
    expected = _SEMANTIC_FIXED_CHANNELS.get(semantics)
    if expected is not None and c != expected:
        raise UVMShapeError(
            f"ChannelSemantics {semantics.value!r} requires {expected} channel(s), got {c}."
        )
    return c


def validate_strided_tensor(tensor: torch.Tensor, *, label: str) -> torch.device:
    """Verify ``tensor`` is a materialized strided CPU/CUDA ``torch.Tensor``."""
    if not isinstance(tensor, torch.Tensor):
        raise UVMConfigError(f"{label} must be a torch.Tensor, got {type(tensor).__name__}.")
    if tensor.is_meta or tensor.layout != torch.strided:
        raise UVMShapeError(
            f"{label} must be a materialized strided tensor (is_meta={tensor.is_meta}, "
            f"layout={tensor.layout})."
        )
    return normalize_device(tensor.device)


def validate_tensor_range(
    tensor: torch.Tensor,
    *,
    policy: PixelRangePolicy,
    normalization: ImageNormalization | None,
    num_channels: int,
    label: str,
) -> None:
    """Validate dtype, finiteness, normalization attachment, and pixel bounds."""
    if tensor.dtype not in SUPPORTED_IMAGE_DTYPES:
        raise UVMDataValidationError(
            f"{label} uses unsupported dtype {tensor.dtype}; expected one of "
            f"{[str(dt) for dt in SUPPORTED_IMAGE_DTYPES]}."
        )

    if policy == PixelRangePolicy.UINT8_0_255:
        if tensor.dtype != torch.uint8:
            raise UVMDataValidationError(
                f"{label} with range_policy='uint8_0_255' requires dtype torch.uint8, "
                f"got {tensor.dtype}."
            )
        if normalization is not None:
            raise UVMConfigError(
                f"{label} with unnormalized range_policy={policy.value!r} "
                "cannot carry normalization."
            )
        return

    if tensor.dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMDataValidationError(
            f"{label} with range_policy={policy.value!r} requires a floating-point dtype "
            f"{[str(dt) for dt in SUPPORTED_FLOAT_DTYPES]}, got {tensor.dtype}."
        )

    assert_finite(tensor, name=label)

    if policy == PixelRangePolicy.NORMALIZED_FLOAT:
        if normalization is None:
            raise UVMConfigError(
                f"{label} with range_policy='normalized_float' requires "
                "ImageNormalization metadata."
            )
        if not isinstance(normalization, ImageNormalization):
            raise UVMConfigError(
                f"normalization must be ImageNormalization, got {type(normalization).__name__}."
            )
        normalization.validate_channels(num_channels)
        return

    if normalization is not None:
        raise UVMConfigError(
            f"{label} with unnormalized range_policy={policy.value!r} cannot attach normalization."
        )

    low, high = UNNORMALIZED_FLOAT_BOUNDS[policy]
    with torch.no_grad():
        min_val = float(tensor.min().item())
        max_val = float(tensor.max().item())
    if min_val < low or max_val > high:
        raise UVMDataValidationError(
            f"{label} pixel values [{min_val:.6g}, {max_val:.6g}] violate "
            f"range_policy={policy.value!r} bounds [{low}, {high}]."
        )


def extract_layout_dims(
    shape: tuple[int, ...],
    layout: ImageLayout,
    *,
    label: str,
) -> tuple[int | None, int, int, int]:
    """Extract ``(N | None, C, H, W)`` according to explicit ``layout``."""
    if layout in BATCHED_IMAGE_LAYOUTS:
        if len(shape) != 4:
            raise UVMShapeError(
                f"{label} requires 4D {layout.value} tensor, got shape {shape} (ndim={len(shape)})."
            )
        if layout == ImageLayout.NCHW:
            n, c, h, w = shape
        else:  # ImageLayout.NHWC
            n, h, w, c = shape
        if n <= 0 or h <= 0 or w <= 0:
            raise UVMShapeError(
                f"{label} {layout.value} dimensions N, H, W must all be >= 1, "
                f"got N={n}, H={h}, W={w}."
            )
        return n, c, h, w

    if len(shape) != 3:
        raise UVMShapeError(
            f"{label} requires 3D {layout.value} tensor, got shape {shape} (ndim={len(shape)})."
        )
    if layout == ImageLayout.CHW:
        c, h, w = shape
    else:  # ImageLayout.HWC
        h, w, c = shape
    if h <= 0 or w <= 0:
        raise UVMShapeError(
            f"{label} {layout.value} spatial dimensions H, W must both be >= 1, got H={h}, W={w}."
        )
    return None, c, h, w


def validate_image_tensor(
    tensor: torch.Tensor,
    *,
    allowed_layouts: tuple[ImageLayout, ...],
    layout: ImageLayout | str,
    channel_semantics: ChannelSemantics | str,
    range_policy: PixelRangePolicy | str,
    normalization: ImageNormalization | None,
    label: str,
) -> tuple[
    ImageLayout, ChannelSemantics, PixelRangePolicy, torch.device, int | None, int, int, int
]:
    """Validate an unbatched (3D) or batched (4D) vision image tensor and metadata."""
    device = validate_strided_tensor(tensor, label=label)
    parsed_layout = parse_layout(layout, allowed=allowed_layouts)
    parsed_semantics = parse_channel_semantics(channel_semantics)
    parsed_policy = parse_range_policy(range_policy)

    shape = tuple(int(d) for d in tensor.shape)
    n, c, h, w = extract_layout_dims(shape, parsed_layout, label=label)
    validate_channel_count(parsed_semantics, c, f"{label}.channels")
    validate_tensor_range(
        tensor,
        policy=parsed_policy,
        normalization=normalization,
        num_channels=c,
        label=label,
    )
    return parsed_layout, parsed_semantics, parsed_policy, device, n, c, h, w


@dataclass(frozen=True)
class ImageNormalization:
    """Immutable per-channel affine normalization specification ``(x - mean) / std``."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    source_range: PixelRangePolicy = PixelRangePolicy.FLOAT_0_1

    def __post_init__(self) -> None:
        if isinstance(self.mean, (str, bytes)) or not isinstance(self.mean, Sequence):
            raise UVMConfigError(
                "ImageNormalization.mean must be a sequence of floats, "
                f"got {type(self.mean).__name__}."
            )
        if isinstance(self.std, (str, bytes)) or not isinstance(self.std, Sequence):
            raise UVMConfigError(
                "ImageNormalization.std must be a sequence of floats, "
                f"got {type(self.std).__name__}."
            )
        if len(self.mean) == 0:
            raise UVMConfigError("ImageNormalization.mean must contain at least one channel value.")
        if len(self.mean) != len(self.std):
            raise UVMConfigError(
                f"ImageNormalization.mean length ({len(self.mean)}) must match "
                f"std length ({len(self.std)})."
            )

        parsed_source = parse_range_policy(self.source_range)
        if parsed_source not in UNNORMALIZED_FLOAT_BOUNDS:
            raise UVMConfigError(
                "ImageNormalization.source_range must be an unnormalized float policy "
                f"{[p.value for p in UNNORMALIZED_FLOAT_BOUNDS]}, got {parsed_source.value!r}."
            )

        cleaned_mean = tuple(
            validate_finite_float(val, f"ImageNormalization.mean[{idx}]")
            for idx, val in enumerate(self.mean)
        )
        cleaned_std = tuple(
            validate_finite_float(
                val, f"ImageNormalization.std[{idx}]", min_value=0.0, strictly_greater=True
            )
            for idx, val in enumerate(self.std)
        )
        object.__setattr__(self, "mean", cleaned_mean)
        object.__setattr__(self, "std", cleaned_std)
        object.__setattr__(self, "source_range", parsed_source)

    @property
    def num_channels(self) -> int:
        """Return channel count covered by this normalization descriptor."""
        return len(self.mean)

    def validate_channels(self, num_channels: int) -> None:
        """Ensure channel count matches ``len(mean)`` and ``len(std)``."""
        c = validate_positive_int(num_channels, "num_channels")
        if c != len(self.mean):
            raise UVMShapeError(
                f"ImageNormalization defines {len(self.mean)} channel(s), "
                f"incompatible with tensor channel count {c}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalization contract to a JSON-safe mapping."""
        return {
            "mean": list(self.mean),
            "std": list(self.std),
            "source_range": self.source_range.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ImageNormalization:
        """Deserialize and validate an ``ImageNormalization`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"ImageNormalization.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {"mean", "std", "source_range"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in ImageNormalization payload: {sorted(unknown)!r}."
            )
        if "mean" not in data or "std" not in data:
            raise UVMConfigError("ImageNormalization payload requires 'mean' and 'std'.")
        raw_mean = data["mean"]
        raw_std = data["std"]
        if isinstance(raw_mean, (str, bytes)) or not isinstance(raw_mean, Sequence):
            raise UVMConfigError("ImageNormalization payload 'mean' must be a sequence.")
        if isinstance(raw_std, (str, bytes)) or not isinstance(raw_std, Sequence):
            raise UVMConfigError("ImageNormalization payload 'std' must be a sequence.")
        return cls(
            mean=tuple(raw_mean),
            std=tuple(raw_std),
            source_range=data.get("source_range", PixelRangePolicy.FLOAT_0_1),
        )


@runtime_checkable
class VisionBatchProtocol(Protocol):
    """Structural contract for validated batched vision image inputs."""

    @property
    def layout(self) -> ImageLayout: ...

    @property
    def channel_semantics(self) -> ChannelSemantics: ...

    @property
    def channels(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def width(self) -> int: ...

    @property
    def range_policy(self) -> PixelRangePolicy: ...

    @property
    def normalization(self) -> ImageNormalization | None: ...

    def validate(self) -> None: ...


@dataclass(frozen=True)
class VisionInputSpec:
    """Portable, JSON-serializable specification describing expected model image inputs."""

    channel_semantics: ChannelSemantics
    num_channels: int
    range_policy: PixelRangePolicy
    layout: ImageLayout = ImageLayout.NCHW
    normalization: ImageNormalization | None = None
    expected_height: int | None = None
    expected_width: int | None = None
    size_divisibility: int | None = None

    def __post_init__(self) -> None:
        parsed_layout = parse_layout(self.layout, allowed=BATCHED_IMAGE_LAYOUTS)
        parsed_semantics = parse_channel_semantics(self.channel_semantics)
        c = validate_channel_count(
            parsed_semantics, self.num_channels, "VisionInputSpec.num_channels"
        )
        parsed_policy = parse_range_policy(self.range_policy)

        norm = self.normalization
        if parsed_policy == PixelRangePolicy.NORMALIZED_FLOAT:
            if not isinstance(norm, ImageNormalization):
                raise UVMConfigError(
                    "VisionInputSpec with range_policy='normalized_float' requires normalization."
                )
            norm.validate_channels(c)
        elif norm is not None:
            raise UVMConfigError(
                f"VisionInputSpec with range_policy={parsed_policy.value!r} "
                "must have normalization=None."
            )

        exp_h = (
            validate_positive_int(self.expected_height, "VisionInputSpec.expected_height")
            if self.expected_height is not None
            else None
        )
        exp_w = (
            validate_positive_int(self.expected_width, "VisionInputSpec.expected_width")
            if self.expected_width is not None
            else None
        )
        div = (
            validate_positive_int(self.size_divisibility, "VisionInputSpec.size_divisibility")
            if self.size_divisibility is not None
            else None
        )
        if div is not None:
            if exp_h is not None and exp_h % div != 0:
                raise UVMConfigError(
                    f"expected_height ({exp_h}) is not divisible by size_divisibility ({div})."
                )
            if exp_w is not None and exp_w % div != 0:
                raise UVMConfigError(
                    f"expected_width ({exp_w}) is not divisible by size_divisibility ({div})."
                )

        object.__setattr__(self, "layout", parsed_layout)
        object.__setattr__(self, "channel_semantics", parsed_semantics)
        object.__setattr__(self, "num_channels", c)
        object.__setattr__(self, "range_policy", parsed_policy)
        object.__setattr__(self, "expected_height", exp_h)
        object.__setattr__(self, "expected_width", exp_w)
        object.__setattr__(self, "size_divisibility", div)

    def validate_batch(self, batch: VisionBatchProtocol) -> None:
        """Verify that ``batch`` strictly conforms to this ``VisionInputSpec``."""
        if not isinstance(batch, VisionBatchProtocol):
            raise UVMConfigError(
                f"Expected VisionImageBatch (VisionBatchProtocol), got {type(batch).__name__}."
            )
        batch.validate()
        if batch.layout != self.layout:
            raise UVMShapeError(
                f"Batch layout {batch.layout.value!r} mismatches spec {self.layout.value!r}."
            )
        if batch.channel_semantics != self.channel_semantics or batch.channels != self.num_channels:
            raise UVMShapeError(
                f"Batch channels ({batch.channel_semantics.value}, C={batch.channels}) mismatch "
                f"spec ({self.channel_semantics.value}, C={self.num_channels})."
            )
        if batch.range_policy != self.range_policy:
            raise UVMDataValidationError(
                f"Batch range_policy {batch.range_policy.value!r} mismatches spec "
                f"{self.range_policy.value!r}."
            )
        if batch.normalization != self.normalization:
            raise UVMDataValidationError(
                "Batch ImageNormalization parameters do not match VisionInputSpec."
            )
        if self.expected_height is not None and batch.height != self.expected_height:
            raise UVMShapeError(
                f"Batch height {batch.height} mismatches expected_height={self.expected_height}."
            )
        if self.expected_width is not None and batch.width != self.expected_width:
            raise UVMShapeError(
                f"Batch width {batch.width} mismatches expected_width={self.expected_width}."
            )
        if self.size_divisibility is not None:
            div = self.size_divisibility
            if batch.height % div != 0 or batch.width % div != 0:
                raise UVMShapeError(
                    f"Batch spatial size {(batch.height, batch.width)} must be divisible by {div}."
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize input contract to a JSON-safe dictionary."""
        return {
            "layout": self.layout.value,
            "channel_semantics": self.channel_semantics.value,
            "num_channels": self.num_channels,
            "range_policy": self.range_policy.value,
            "normalization": (
                self.normalization.to_dict() if self.normalization is not None else None
            ),
            "expected_height": self.expected_height,
            "expected_width": self.expected_width,
            "size_divisibility": self.size_divisibility,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VisionInputSpec:
        """Deserialize and validate a ``VisionInputSpec`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"VisionInputSpec.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "layout",
            "channel_semantics",
            "num_channels",
            "range_policy",
            "normalization",
            "expected_height",
            "expected_width",
            "size_divisibility",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown keys in VisionInputSpec payload: {sorted(unknown)!r}.")
        for req in ("channel_semantics", "num_channels", "range_policy"):
            if req not in data:
                raise UVMConfigError(f"VisionInputSpec payload missing required key {req!r}.")
        raw_norm = data.get("normalization")
        norm = ImageNormalization.from_dict(raw_norm) if raw_norm is not None else None
        return cls(
            channel_semantics=data["channel_semantics"],
            num_channels=data["num_channels"],
            range_policy=data["range_policy"],
            layout=data.get("layout", ImageLayout.NCHW),
            normalization=norm,
            expected_height=data.get("expected_height"),
            expected_width=data.get("expected_width"),
            size_divisibility=data.get("size_divisibility"),
        )

    def to_preprocessing_spec(self, *, version: int = 1) -> PreprocessingSpec:
        """Wrap this input contract inside an immutable IMI-1 ``PreprocessingSpec``."""
        validated_version = _validate_vision_preprocessing_version(
            version, context="VisionInputSpec PreprocessingSpec"
        )
        return PreprocessingSpec(
            name=VISION_PREPROCESSING_SPEC_NAME,
            version=validated_version,
            params=self.to_dict(),
        )

    @classmethod
    def from_preprocessing_spec(cls, spec: PreprocessingSpec) -> VisionInputSpec:
        """Extract and validate a ``VisionInputSpec`` from an IMI-1 ``PreprocessingSpec``."""
        if not isinstance(spec, PreprocessingSpec):
            raise UVMConfigError(
                f"Expected PreprocessingSpec, got {type(spec).__name__}."
            )
        if spec.spec_hash != spec.compute_hash():
            raise UVMConfigError("PreprocessingSpec failed hash integrity verification.")
        if spec.name != VISION_PREPROCESSING_SPEC_NAME:
            raise UVMConfigError(
                f"Incompatible PreprocessingSpec.name {spec.name!r}; "
                f"expected {VISION_PREPROCESSING_SPEC_NAME!r}."
            )
        _validate_vision_preprocessing_version(
            spec.version, context=f"{VISION_PREPROCESSING_SPEC_NAME!r} PreprocessingSpec"
        )
        if len(spec.steps) > 0:
            raise UVMConfigError(
                f"Unsupported non-empty PreprocessingSpec.steps ({len(spec.steps)} step(s)) for "
                f"{VISION_PREPROCESSING_SPEC_NAME!r} v{spec.version}: explicit preprocessing steps "
                f"are not supported yet ({list(spec.steps)!r})."
            )
        raw_params = unfreeze_to_json(spec.params, "PreprocessingSpec.params")
        return cls.from_dict(raw_params)
