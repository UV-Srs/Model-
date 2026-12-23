"""Filesystem safety, image header/pixel decoding, and structured manifest parsing.

Purpose:
    Provide strict fail-loud I/O helpers for ``uvm.data.vision`` including path
    traversal prevention, chunked SHA-256 hashing, NaN-rejecting JSON/JSONL parsing,
    DTD/XXE-guarded XML parsing, optional PyYAML loading, and EXIF-aware Pillow
    image inspection and decoding.

Dependencies:
    Standard library, ``numpy``, ``torch``, optional ``Pillow`` / ``PyYAML``,
    ``uvm.core.exceptions``, ``uvm.core.schema``, ``uvm.vision.core``.
    Never imports ``torch.nn``, ``uvm.tasks``, or ``uvm.architectures``.
"""

from __future__ import annotations

import hashlib
import json
import ntpath
import posixpath
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import validate_non_empty_str
from uvm.vision.core import ChannelSemantics

EXIF_ORIENTATION_TAG: int = 0x0112  # 274
_ORIENTATION_SWAPS_HW: frozenset[int] = frozenset({5, 6, 7, 8})
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_UNSAFE_XML_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)

AlphaHandling = Literal["strip", "reject"]


@dataclass(frozen=True, slots=True)
class DecodedImageRecord:
    """Decoded HWC uint8 image tensor and verified EXIF orientation geometry."""

    tensor_hwc_uint8: torch.Tensor
    raw_size: tuple[int, int]
    post_size: tuple[int, int]
    exif_orientation: int
    did_transpose: bool
    channel_semantics: ChannelSemantics


def _require_pillow() -> tuple[Any, Any, type[Exception]]:
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as exc:
        raise UVMConfigError(
            "Pillow is required for vision image decoding and resizing; install 'uvm[data]' "
            "(Pillow==12.3.0)."
        ) from exc
    return Image, ImageOps, UnidentifiedImageError


def require_pyyaml() -> Any:
    """Import and return PyYAML safely, failing loudly if optional dependency is absent."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise UVMConfigError(
            "PyYAML is required to parse YAML dataset configs; install 'uvm[data]' "
            "(PyYAML==6.0.3)."
        ) from exc
    return yaml


def _reject_json_nonfinite(constant: str) -> Any:
    raise UVMDataValidationError(
        f"Non-finite JSON constant {constant!r} is forbidden in UVM dataset manifests."
    )


def normalize_relative_posix_path(rel_path: str | Path, *, label: str = "path") -> str:
    """Validate a portable relative path without machine prefixes or traversal segments."""
    raw = str(rel_path) if isinstance(rel_path, Path) else rel_path
    if not isinstance(raw, str) or not raw.strip():
        raise UVMDataValidationError(
            f"{label} must be a non-empty relative path, got {rel_path!r}."
        )
    cleaned = raw.strip().replace("\\", "/")
    if (
        cleaned.startswith("/")
        or ntpath.isabs(cleaned)
        or posixpath.isabs(cleaned)
        or _WINDOWS_DRIVE_RE.match(cleaned) is not None
        or cleaned.lower().startswith("file:")
    ):
        raise UVMDataValidationError(
            f"{label} must be a relative path within dataset root, got {rel_path!r}."
        )
    parts = [part for part in cleaned.split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts):
        raise UVMDataValidationError(
            f"{label} contains forbidden parent traversal or empty path: {rel_path!r}."
        )
    return "/".join(parts)


def resolve_safe_path(
    root: Path,
    rel_path: str | Path,
    *,
    must_exist: bool = True,
    expect_dir: bool = False,
    label: str = "path",
) -> tuple[Path, str]:
    """Resolve ``rel_path`` inside ``root``, rejecting path escapes and missing files."""
    if not isinstance(root, Path):
        raise UVMConfigError(f"Dataset root must be a pathlib.Path, got {type(root).__name__}.")
    root_resolved = root.resolve()
    posix_rel = normalize_relative_posix_path(rel_path, label=label)
    candidate = root_resolved.joinpath(*posix_rel.split("/"))
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise UVMDataValidationError(
            f"{label} {rel_path!r} escapes dataset root {str(root_resolved)!r}."
        )
    if must_exist:
        if expect_dir and not resolved.is_dir():
            raise UVMDataValidationError(
                f"{label} directory not found inside dataset root: {posix_rel!r}."
            )
        if not expect_dir and not resolved.is_file():
            raise UVMDataValidationError(
                f"{label} file not found inside dataset root: {posix_rel!r}."
            )
    return resolved, posix_rel


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute streaming lowercase hexadecimal SHA-256 digest of file ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_mapping(path: Path, *, label: str = "JSON manifest") -> dict[str, Any]:
    """Parse UTF-8 JSON file requiring a mapping root and strictly finite numbers."""
    try:
        text = path.read_text(encoding="utf-8")
        payload = json.loads(text, parse_constant=_reject_json_nonfinite)
    except UnicodeDecodeError as exc:
        raise UVMDataValidationError(f"{label} {path.name!r} is not valid UTF-8: {exc}.") from exc
    except json.JSONDecodeError as exc:
        raise UVMDataValidationError(f"Malformed {label} {path.name!r}: {exc}.") from exc
    if not isinstance(payload, dict):
        raise UVMDataValidationError(
            f"{label} {path.name!r} must decode to a JSON object, got {type(payload).__name__}."
        )
    return payload


def load_jsonl_records(path: Path, *, label: str = "JSONL manifest") -> list[dict[str, Any]]:
    """Parse line-delimited JSON records, failing loudly on malformed lines."""
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise UVMDataValidationError(f"{label} {path.name!r} is not valid UTF-8: {exc}.") from exc

    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped, parse_constant=_reject_json_nonfinite)
        except json.JSONDecodeError as exc:
            raise UVMDataValidationError(
                f"Malformed JSON in {label} {path.name!r} line {line_no}: {exc}."
            ) from exc
        except UVMDataValidationError as exc:
            raise UVMDataValidationError(
                f"Invalid JSON value in {label} {path.name!r} line {line_no}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise UVMDataValidationError(
                f"{label} {path.name!r} line {line_no} must be a JSON object, "
                f"got {type(obj).__name__}."
            )
        records.append(obj)
    return records


def parse_safe_xml_file(path: Path, *, label: str = "XML annotation") -> ET.Element:
    """Parse an XML file while blocking DTD and external/expansion entity declarations."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise UVMDataValidationError(f"Failed reading {label} {path.name!r}: {exc}.") from exc
    if _UNSAFE_XML_DECL_RE.search(raw_bytes) is not None:
        raise UVMDataValidationError(
            f"{label} {path.name!r} contains forbidden DOCTYPE or ENTITY declaration."
        )
    try:
        return ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        raise UVMDataValidationError(f"Malformed {label} {path.name!r}: {exc}.") from exc


def load_yaml_mapping(path: Path, *, label: str = "YAML config") -> dict[str, Any]:
    """Safely parse a UTF-8 YAML file requiring a mapping root."""
    yaml = require_pyyaml()
    try:
        text = path.read_text(encoding="utf-8")
        payload = yaml.safe_load(text)
    except UnicodeDecodeError as exc:
        raise UVMDataValidationError(f"{label} {path.name!r} is not valid UTF-8: {exc}.") from exc
    except yaml.YAMLError as exc:
        raise UVMDataValidationError(f"Malformed {label} {path.name!r}: {exc}.") from exc
    if not isinstance(payload, Mapping):
        raise UVMDataValidationError(
            f"{label} {path.name!r} must decode to a mapping, got {type(payload).__name__}."
        )
    return dict(payload)


def _extract_exif_orientation(img: Any, *, path: Path) -> int:
    try:
        exif = img.getexif()
    except Exception as exc:
        raise UVMDataValidationError(
            f"Failed reading EXIF metadata from image {path.name!r}: {exc}."
        ) from exc
    if exif is None or EXIF_ORIENTATION_TAG not in exif:
        return 1
    raw_tag = exif.get(EXIF_ORIENTATION_TAG)
    if isinstance(raw_tag, bool) or not isinstance(raw_tag, int) or not (1 <= raw_tag <= 8):
        raise UVMDataValidationError(
            f"Image {path.name!r} has unsupported EXIF Orientation {raw_tag!r}; expected 1..8."
        )
    return raw_tag


def inspect_image_header(
    path: Path,
    *,
    apply_exif_transpose: bool = True,
) -> tuple[tuple[int, int], tuple[int, int], int]:
    """Read image ``(raw_hw, post_exif_hw, exif_orientation)`` without decoding pixel arrays."""
    if not isinstance(apply_exif_transpose, bool):
        raise UVMConfigError(
            f"apply_exif_transpose must be bool, got {type(apply_exif_transpose).__name__}."
        )
    Image, _, UnidentifiedImageError = _require_pillow()
    try:
        with Image.open(path) as img:
            w_raw, h_raw = int(img.width), int(img.height)
            if w_raw <= 0 or h_raw <= 0:
                raise UVMDataValidationError(
                    f"Image {path.name!r} reported invalid non-positive size {(h_raw, w_raw)}."
                )
            orientation = _extract_exif_orientation(img, path=path)
    except UVMDataValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UVMDataValidationError(
            f"Corrupt or unreadable image header {path.name!r}: {exc}."
        ) from exc

    raw_size = (h_raw, w_raw)
    if apply_exif_transpose and orientation in _ORIENTATION_SWAPS_HW:
        post_size = (w_raw, h_raw)
    else:
        post_size = raw_size
    return raw_size, post_size, orientation


def _convert_pil_mode(
    img: Any,
    *,
    channel_semantics: ChannelSemantics,
    alpha_handling: AlphaHandling,
    path: Path,
) -> Any:
    if alpha_handling not in {"strip", "reject"}:
        raise UVMConfigError(
            f"alpha_handling must be 'strip' or 'reject', got {alpha_handling!r}."
        )
    src_mode = validate_non_empty_str(getattr(img, "mode", ""), "PIL.Image.mode")
    has_alpha = src_mode in {"RGBA", "LA", "RGBa", "La", "PA"} or (
        src_mode == "P" and "transparency" in getattr(img, "info", {})
    )
    if channel_semantics == ChannelSemantics.RGBA:
        return img.convert("RGBA")
    if channel_semantics == ChannelSemantics.RGB:
        if has_alpha and alpha_handling == "reject":
            raise UVMDataValidationError(
                f"Image {path.name!r} (mode={src_mode!r}) has alpha channel while "
                "alpha_handling='reject' for ChannelSemantics.RGB."
            )
        if src_mode not in {"1", "L", "P", "RGB", "RGBA", "LA", "PA", "CMYK", "YCbCr"}:
            raise UVMDataValidationError(
                f"Unsupported image mode {src_mode!r} in {path.name!r} for RGB conversion."
            )
        return img.convert("RGB")
    if channel_semantics == ChannelSemantics.GRAYSCALE:
        if has_alpha and alpha_handling == "reject":
            raise UVMDataValidationError(
                f"Image {path.name!r} (mode={src_mode!r}) has alpha channel while "
                "alpha_handling='reject' for ChannelSemantics.GRAYSCALE."
            )
        if src_mode not in {"1", "L", "P", "RGB", "RGBA", "LA", "PA"}:
            raise UVMDataValidationError(
                f"Unsupported image mode {src_mode!r} in {path.name!r} for GRAYSCALE conversion."
            )
        return img.convert("L")
    raise UVMConfigError(
        f"Image decoding does not support ChannelSemantics {channel_semantics.value!r}."
    )


def decode_image_file(
    path: Path,
    *,
    channel_semantics: ChannelSemantics,
    apply_exif_transpose: bool = True,
    alpha_handling: AlphaHandling = "strip",
) -> DecodedImageRecord:
    """Decode image file into contiguous CPU uint8 ``HWC`` tensor with EXIF metadata."""
    if not isinstance(apply_exif_transpose, bool):
        raise UVMConfigError(
            f"apply_exif_transpose must be bool, got {type(apply_exif_transpose).__name__}."
        )
    Image, ImageOps, UnidentifiedImageError = _require_pillow()
    try:
        with Image.open(path) as opened:
            w_raw, h_raw = int(opened.width), int(opened.height)
            if w_raw <= 0 or h_raw <= 0:
                raise UVMDataValidationError(
                    f"Image {path.name!r} reported invalid non-positive size {(h_raw, w_raw)}."
                )
            raw_size = (h_raw, w_raw)
            orientation = _extract_exif_orientation(opened, path=path)
            opened.load()
            if apply_exif_transpose and orientation != 1:
                oriented = ImageOps.exif_transpose(opened)
                did_transpose = True
            else:
                oriented = opened
                did_transpose = False
            post_size = (int(oriented.height), int(oriented.width))
            converted = _convert_pil_mode(
                oriented,
                channel_semantics=channel_semantics,
                alpha_handling=alpha_handling,
                path=path,
            )
            arr = np.array(converted, dtype=np.uint8, copy=True)
    except (UVMConfigError, UVMDataValidationError):
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UVMDataValidationError(
            f"Failed decoding image {path.name!r}: {exc}."
        ) from exc

    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise UVMDataValidationError(
            f"Decoded image {path.name!r} produced invalid array shape {arr.shape}."
        )
    tensor = torch.from_numpy(np.ascontiguousarray(arr).copy())
    return DecodedImageRecord(
        tensor_hwc_uint8=tensor,
        raw_size=raw_size,
        post_size=post_size,
        exif_orientation=orientation,
        did_transpose=did_transpose,
        channel_semantics=channel_semantics,
    )


def inspect_mask_png_header(path: Path) -> tuple[int, int]:
    """Read a lossless single-channel PNG mask's ``(H, W)`` without decoding pixel arrays."""
    Image, _, UnidentifiedImageError = _require_pillow()
    try:
        with Image.open(path) as img:
            if getattr(img, "format", None) != "PNG":
                raise UVMDataValidationError(
                    f"Segmentation mask {path.name!r} must be lossless PNG, "
                    f"got format={getattr(img, 'format', None)!r}."
                )
            src_mode = validate_non_empty_str(getattr(img, "mode", ""), "PIL.Image.mode")
            if src_mode not in {"L", "P"}:
                raise UVMDataValidationError(
                    f"Segmentation mask {path.name!r} must be single-channel 'L' or 'P' PNG, "
                    f"got mode={src_mode!r}."
                )
            w_raw, h_raw = int(img.width), int(img.height)
            if w_raw <= 0 or h_raw <= 0:
                raise UVMDataValidationError(
                    f"Segmentation mask {path.name!r} reported invalid non-positive size "
                    f"{(h_raw, w_raw)}."
                )
            return (h_raw, w_raw)
    except UVMDataValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UVMDataValidationError(
            f"Corrupt or unreadable mask header {path.name!r}: {exc}."
        ) from exc


def decode_mask_png_file(path: Path) -> torch.Tensor:
    """Decode a lossless single-channel PNG mask into a 2D ``(H, W)`` ``int64`` tensor."""
    Image, _, UnidentifiedImageError = _require_pillow()
    try:
        with Image.open(path) as img:
            if getattr(img, "format", None) != "PNG":
                raise UVMDataValidationError(
                    f"Segmentation mask {path.name!r} must be lossless PNG, "
                    f"got format={getattr(img, 'format', None)!r}."
                )
            src_mode = validate_non_empty_str(getattr(img, "mode", ""), "PIL.Image.mode")
            if src_mode not in {"L", "P"}:
                raise UVMDataValidationError(
                    f"Segmentation mask {path.name!r} must be single-channel 'L' or 'P' PNG, "
                    f"got mode={src_mode!r}."
                )
            arr = np.array(img, dtype=np.int64, copy=True)
    except (UVMConfigError, UVMDataValidationError):
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UVMDataValidationError(
            f"Failed decoding segmentation mask {path.name!r}: {exc}."
        ) from exc

    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise UVMDataValidationError(
            f"Decoded segmentation mask {path.name!r} produced invalid shape {arr.shape}."
        )
    return torch.from_numpy(np.ascontiguousarray(arr).copy()).to(dtype=torch.int64)


__all__ = [
    "EXIF_ORIENTATION_TAG",
    "AlphaHandling",
    "DecodedImageRecord",
    "decode_image_file",
    "decode_mask_png_file",
    "inspect_image_header",
    "load_json_mapping",
    "load_jsonl_records",
    "load_yaml_mapping",
    "normalize_relative_posix_path",
    "parse_safe_xml_file",
    "require_pyyaml",
    "resolve_safe_path",
    "sha256_bytes",
    "sha256_file",
]
