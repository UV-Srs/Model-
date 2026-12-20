"""Immutable export configuration, artifact manifest, and report contracts.

Purpose:
    Define versioned, SHA-256-verified deployment bundle contracts for
    ``uvm.export`` without coupling to training checkpoints, dataset loaders,
    or workspace internals.

Public Interfaces:
    - ``DEPLOYMENT_BUNDLE_FORMAT_VERSION``
    - ``SUPPORTED_BUNDLE_FORMAT_VERSIONS``
    - ``SUPPORTED_EXPORT_FORMATS``
    - ``ExportFormat``
    - ``ExportConfig``
    - ``ExportArtifact``
    - ``ExportReport``
    - ``compute_file_sha256``
    - ``validate_bundle_relpath``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``hashlib``, ``pathlib``,
    ``re``, ``typing``, ``uvm.core.exceptions``, ``uvm.core.schema``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from uvm.core.exceptions import UVMConfigError, UVMExportError
from uvm.core.schema import (
    canonical_json_sha256,
    validate_finite_float,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_positive_int,
)

DEPLOYMENT_BUNDLE_FORMAT_VERSION = 1
SUPPORTED_BUNDLE_FORMAT_VERSIONS: tuple[int, ...] = (1,)
ExportFormat = Literal["pt", "safetensors", "onnx"]
SUPPORTED_EXPORT_FORMATS: tuple[ExportFormat, ...] = ("pt", "safetensors", "onnx")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a regular file."""
    if not path.is_file():
        raise UVMExportError(f"Cannot compute SHA-256; file does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_sha256_hex(value: Any, name: str) -> str:
    """Validate that ``value`` is a 64-character lowercase SHA-256 hex string."""
    if not isinstance(value, str) or _SHA256_HEX_RE.match(value) is None:
        raise UVMExportError(
            f"{name} must be a 64-character lowercase SHA-256 hex digest, got {value!r}."
        )
    return value


def validate_bundle_relpath(rel_path: Any, *, label: str = "rel_path") -> str:
    """Validate a safe POSIX relative path inside a deployment bundle."""
    cleaned = validate_non_empty_str(rel_path, label)
    if "\\" in cleaned or cleaned.startswith("/"):
        raise UVMExportError(
            f"{label} must be a relative POSIX path without backslashes, got {rel_path!r}."
        )
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise UVMExportError(f"{label} contains unsafe path traversal segments: {rel_path!r}.")
    return "/".join(parts)


@dataclass(frozen=True)
class ExportConfig:
    """Validated configuration controlling deployment bundle generation."""

    formats: tuple[ExportFormat, ...] = ("pt",)
    overwrite: bool = False
    include_training_metadata: bool = True
    include_evaluation_metrics: bool = True
    generate_inference_doc: bool = True
    strict_optional_dependencies: bool = True
    onnx_opset_version: int = 17
    onnx_dynamic_batch: bool = True
    onnx_input_size_hw: tuple[int, int] | None = None
    onnx_atol: float = 1e-4
    onnx_rtol: float = 1e-3

    def __post_init__(self) -> None:
        if (
            isinstance(self.formats, (str, bytes))
            or not isinstance(self.formats, Sequence)
            or len(self.formats) == 0
        ):
            raise UVMConfigError(
                "ExportConfig.formats must be a non-empty sequence of export formats."
            )
        seen: set[str] = set()
        cleaned: list[ExportFormat] = []
        for idx, raw_fmt in enumerate(self.formats):
            if not isinstance(raw_fmt, str) or raw_fmt not in SUPPORTED_EXPORT_FORMATS:
                raise UVMConfigError(
                    f"ExportConfig.formats[{idx}] unsupported ({raw_fmt!r}); "
                    f"expected one of {SUPPORTED_EXPORT_FORMATS}."
                )
            if raw_fmt in seen:
                raise UVMConfigError(
                    f"Duplicate export format {raw_fmt!r} in ExportConfig.formats."
                )
            seen.add(raw_fmt)
            cleaned.append(raw_fmt)

        for flag_name, flag_val in (
            ("overwrite", self.overwrite),
            ("include_training_metadata", self.include_training_metadata),
            ("include_evaluation_metrics", self.include_evaluation_metrics),
            ("generate_inference_doc", self.generate_inference_doc),
            ("strict_optional_dependencies", self.strict_optional_dependencies),
            ("onnx_dynamic_batch", self.onnx_dynamic_batch),
        ):
            if not isinstance(flag_val, bool):
                raise UVMConfigError(f"ExportConfig.{flag_name} must be a bool.")

        opset = validate_positive_int(self.onnx_opset_version, "ExportConfig.onnx_opset_version")
        if opset < 11:
            raise UVMConfigError(
                f"ExportConfig.onnx_opset_version must be >= 11, got {opset}."
            )
        cleaned_hw: tuple[int, int] | None = None
        if self.onnx_input_size_hw is not None:
            if (
                isinstance(self.onnx_input_size_hw, (str, bytes))
                or not isinstance(self.onnx_input_size_hw, Sequence)
                or len(self.onnx_input_size_hw) != 2
            ):
                raise UVMConfigError("ExportConfig.onnx_input_size_hw must be (H, W) or None.")
            h_val = validate_positive_int(
                self.onnx_input_size_hw[0], "ExportConfig.onnx_input_size_hw[0]"
            )
            w_val = validate_positive_int(
                self.onnx_input_size_hw[1], "ExportConfig.onnx_input_size_hw[1]"
            )
            cleaned_hw = (h_val, w_val)

        atol = validate_finite_float(
            self.onnx_atol, "ExportConfig.onnx_atol", min_value=0.0, strictly_greater=True
        )
        rtol = validate_finite_float(
            self.onnx_rtol, "ExportConfig.onnx_rtol", min_value=0.0, strictly_greater=True
        )

        object.__setattr__(self, "formats", tuple(cleaned))
        object.__setattr__(self, "onnx_opset_version", opset)
        object.__setattr__(self, "onnx_input_size_hw", cleaned_hw)
        object.__setattr__(self, "onnx_atol", atol)
        object.__setattr__(self, "onnx_rtol", rtol)


@dataclass(frozen=True)
class ExportArtifact:
    """Immutable descriptor and SHA-256 integrity record for one exported bundle file."""

    name: str
    rel_path: str
    format: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        cleaned_name = validate_non_empty_str(self.name, "ExportArtifact.name")
        cleaned_rel = validate_bundle_relpath(self.rel_path, label="ExportArtifact.rel_path")
        cleaned_fmt = validate_non_empty_str(self.format, "ExportArtifact.format")
        cleaned_sha = validate_sha256_hex(self.sha256, "ExportArtifact.sha256")
        size_val = validate_non_negative_int(self.size_bytes, "ExportArtifact.size_bytes")

        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "rel_path", cleaned_rel)
        object.__setattr__(self, "format", cleaned_fmt)
        object.__setattr__(self, "sha256", cleaned_sha)
        object.__setattr__(self, "size_bytes", size_val)

    def to_dict(self) -> dict[str, Any]:
        """Serialize artifact record to JSON-compatible primitives."""
        return {
            "name": self.name,
            "rel_path": self.rel_path,
            "format": self.format,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ExportArtifact:
        """Deserialize and validate an ``ExportArtifact`` dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMExportError(
                f"ExportArtifact payload must be Mapping, got {type(payload).__name__}."
            )
        allowed = {"name", "rel_path", "format", "sha256", "size_bytes"}
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise UVMExportError(f"Unknown keys in ExportArtifact: {sorted(unknown)!r}.")
        for req in allowed:
            if req not in payload:
                raise UVMExportError(f"ExportArtifact missing required field {req!r}.")
        return cls(
            name=payload["name"],
            rel_path=payload["rel_path"],
            format=payload["format"],
            sha256=payload["sha256"],
            size_bytes=payload["size_bytes"],
        )


@dataclass(frozen=True)
class ONNXParityReport:
    """Immutable record of mandatory ONNX Runtime numerical parity verification."""

    passed: bool
    opset_version: int
    dynamic_batch: bool
    input_shape: tuple[int, ...]
    output_names: tuple[str, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    max_abs_diff: float
    max_rel_diff: float
    atol: float
    rtol: float
    onnx_version: str
    onnxruntime_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise UVMExportError("ONNXParityReport.passed must be a bool.")
        if not isinstance(self.dynamic_batch, bool):
            raise UVMExportError("ONNXParityReport.dynamic_batch must be a bool.")
        opset = validate_positive_int(self.opset_version, "ONNXParityReport.opset_version")
        if (
            isinstance(self.input_shape, (str, bytes))
            or not isinstance(self.input_shape, Sequence)
            or not self.input_shape
        ):
            raise UVMExportError("ONNXParityReport.input_shape must be a non-empty int sequence.")
        in_shape = tuple(
            validate_positive_int(d, "ONNXParityReport.input_shape[]") for d in self.input_shape
        )
        if (
            isinstance(self.output_names, (str, bytes))
            or not isinstance(self.output_names, Sequence)
            or not self.output_names
        ):
            raise UVMExportError("ONNXParityReport.output_names must be non-empty.")
        out_names = tuple(
            validate_non_empty_str(n, "ONNXParityReport.output_names[]")
            for n in self.output_names
        )
        if (
            isinstance(self.output_shapes, (str, bytes))
            or not isinstance(self.output_shapes, Sequence)
            or len(self.output_shapes) != len(out_names)
        ):
            raise UVMExportError(
                "ONNXParityReport.output_shapes length must match output_names."
            )
        out_shapes = tuple(
            tuple(validate_non_negative_int(d, "ONNXParityReport.output_shapes[][]") for d in shp)
            for shp in self.output_shapes
        )
        abs_d = validate_finite_float(
            self.max_abs_diff, "ONNXParityReport.max_abs_diff", min_value=0.0
        )
        rel_d = validate_finite_float(
            self.max_rel_diff, "ONNXParityReport.max_rel_diff", min_value=0.0
        )
        atol_v = validate_finite_float(
            self.atol, "ONNXParityReport.atol", min_value=0.0, strictly_greater=True
        )
        rtol_v = validate_finite_float(
            self.rtol, "ONNXParityReport.rtol", min_value=0.0, strictly_greater=True
        )
        onnx_v = validate_non_empty_str(self.onnx_version, "ONNXParityReport.onnx_version")
        ort_v = validate_non_empty_str(
            self.onnxruntime_version, "ONNXParityReport.onnxruntime_version"
        )

        object.__setattr__(self, "opset_version", opset)
        object.__setattr__(self, "input_shape", in_shape)
        object.__setattr__(self, "output_names", out_names)
        object.__setattr__(self, "output_shapes", out_shapes)
        object.__setattr__(self, "max_abs_diff", abs_d)
        object.__setattr__(self, "max_rel_diff", rel_d)
        object.__setattr__(self, "atol", atol_v)
        object.__setattr__(self, "rtol", rtol_v)
        object.__setattr__(self, "onnx_version", onnx_v)
        object.__setattr__(self, "onnxruntime_version", ort_v)

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity report to JSON-compatible primitives."""
        return {
            "passed": self.passed,
            "opset_version": self.opset_version,
            "dynamic_batch": self.dynamic_batch,
            "input_shape": list(self.input_shape),
            "output_names": list(self.output_names),
            "output_shapes": [list(s) for s in self.output_shapes],
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "atol": self.atol,
            "rtol": self.rtol,
            "onnx_version": self.onnx_version,
            "onnxruntime_version": self.onnxruntime_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ONNXParityReport:
        """Deserialize and validate an ``ONNXParityReport`` dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMExportError(
                f"ONNXParityReport payload must be Mapping, got {type(payload).__name__}."
            )
        allowed = {
            "passed",
            "opset_version",
            "dynamic_batch",
            "input_shape",
            "output_names",
            "output_shapes",
            "max_abs_diff",
            "max_rel_diff",
            "atol",
            "rtol",
            "onnx_version",
            "onnxruntime_version",
        }
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise UVMExportError(f"Unknown keys in ONNXParityReport: {sorted(unknown)!r}.")
        for req in allowed:
            if req not in payload:
                raise UVMExportError(f"ONNXParityReport missing required field {req!r}.")
        return cls(
            passed=payload["passed"],
            opset_version=payload["opset_version"],
            dynamic_batch=payload["dynamic_batch"],
            input_shape=tuple(payload["input_shape"]),
            output_names=tuple(payload["output_names"]),
            output_shapes=tuple(tuple(s) for s in payload["output_shapes"]),
            max_abs_diff=payload["max_abs_diff"],
            max_rel_diff=payload["max_rel_diff"],
            atol=payload["atol"],
            rtol=payload["rtol"],
            onnx_version=payload["onnx_version"],
            onnxruntime_version=payload["onnxruntime_version"],
        )


@dataclass(frozen=True)
class ExportReport:
    """Immutable, hashed manifest summarizing and certifying a deployment bundle."""

    model_id: str
    architecture_name: str
    task_type: str
    architecture_hash: str
    output_schema_hash: str
    exported_at_utc: str
    formats: tuple[str, ...]
    artifacts: tuple[ExportArtifact, ...]
    bundle_dir: Path | None = None
    preprocessing_hash: str | None = None
    generation_id: int | None = None
    onnx_parity: ONNXParityReport | None = None
    warnings: tuple[str, ...] = ()
    bundle_format_version: int = DEPLOYMENT_BUNDLE_FORMAT_VERSION
    manifest_hash: str = ""

    def __post_init__(self) -> None:
        if (
            isinstance(self.bundle_format_version, bool)
            or not isinstance(self.bundle_format_version, int)
            or self.bundle_format_version not in SUPPORTED_BUNDLE_FORMAT_VERSIONS
        ):
            raise UVMExportError(
                f"Unsupported bundle_format_version {self.bundle_format_version!r}; "
                f"supported: {SUPPORTED_BUNDLE_FORMAT_VERSIONS}."
            )
        mid = validate_non_empty_str(self.model_id, "ExportReport.model_id")
        arch = validate_non_empty_str(self.architecture_name, "ExportReport.architecture_name")
        ttype = validate_non_empty_str(self.task_type, "ExportReport.task_type")
        arch_h = validate_sha256_hex(self.architecture_hash, "ExportReport.architecture_hash")
        out_h = validate_sha256_hex(self.output_schema_hash, "ExportReport.output_schema_hash")
        exp_at = validate_non_empty_str(self.exported_at_utc, "ExportReport.exported_at_utc")

        preproc_h = (
            validate_sha256_hex(self.preprocessing_hash, "ExportReport.preprocessing_hash")
            if self.preprocessing_hash is not None
            else None
        )
        gid = (
            validate_positive_int(self.generation_id, "ExportReport.generation_id")
            if self.generation_id is not None
            else None
        )

        if isinstance(self.formats, (str, bytes)) or not isinstance(self.formats, Sequence):
            raise UVMExportError("ExportReport.formats must be a Sequence[str].")
        cleaned_fmts = tuple(
            validate_non_empty_str(f, "ExportReport.formats[]") for f in self.formats
        )
        if not cleaned_fmts:
            raise UVMExportError("ExportReport.formats cannot be empty.")

        if isinstance(self.artifacts, (str, bytes)) or not isinstance(self.artifacts, Sequence):
            raise UVMExportError("ExportReport.artifacts must be a Sequence[ExportArtifact].")
        cleaned_arts: list[ExportArtifact] = []
        seen_names: set[str] = set()
        seen_paths: set[str] = set()
        for idx, art in enumerate(self.artifacts):
            if not isinstance(art, ExportArtifact):
                raise UVMExportError(
                    f"ExportReport.artifacts[{idx}] must be ExportArtifact, "
                    f"got {type(art).__name__}."
                )
            if art.name in seen_names:
                raise UVMExportError(f"Duplicate artifact name {art.name!r} in ExportReport.")
            if art.rel_path in seen_paths:
                raise UVMExportError(
                    f"Duplicate artifact rel_path {art.rel_path!r} in ExportReport."
                )
            seen_names.add(art.name)
            seen_paths.add(art.rel_path)
            cleaned_arts.append(art)
        if not cleaned_arts:
            raise UVMExportError("ExportReport.artifacts cannot be empty.")

        if isinstance(self.warnings, (str, bytes)) or not isinstance(self.warnings, Sequence):
            raise UVMExportError("ExportReport.warnings must be a Sequence[str].")
        cleaned_warns = tuple(
            validate_non_empty_str(w, "ExportReport.warnings[]") for w in self.warnings
        )

        resolved_dir = Path(self.bundle_dir) if self.bundle_dir is not None else None
        if self.onnx_parity is not None and not isinstance(self.onnx_parity, ONNXParityReport):
            raise UVMExportError("ExportReport.onnx_parity must be ONNXParityReport or None.")

        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "architecture_name", arch)
        object.__setattr__(self, "task_type", ttype)
        object.__setattr__(self, "architecture_hash", arch_h)
        object.__setattr__(self, "output_schema_hash", out_h)
        object.__setattr__(self, "exported_at_utc", exp_at)
        object.__setattr__(self, "preprocessing_hash", preproc_h)
        object.__setattr__(self, "generation_id", gid)
        object.__setattr__(self, "formats", cleaned_fmts)
        object.__setattr__(self, "artifacts", tuple(cleaned_arts))
        object.__setattr__(self, "warnings", cleaned_warns)
        object.__setattr__(self, "bundle_dir", resolved_dir)

        expected_hash = self.compute_hash()
        if not self.manifest_hash:
            object.__setattr__(self, "manifest_hash", expected_hash)
        else:
            provided = validate_sha256_hex(self.manifest_hash, "ExportReport.manifest_hash")
            if provided != expected_hash:
                raise UVMExportError(
                    "ExportReport.manifest_hash verification failed "
                    f"(expected {expected_hash}, got {provided})."
                )
            object.__setattr__(self, "manifest_hash", provided)

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 over the portable manifest fields."""
        payload = {
            "bundle_format_version": self.bundle_format_version,
            "model_id": self.model_id,
            "architecture_name": self.architecture_name,
            "task_type": self.task_type,
            "architecture_hash": self.architecture_hash,
            "output_schema_hash": self.output_schema_hash,
            "preprocessing_hash": self.preprocessing_hash,
            "generation_id": self.generation_id,
            "exported_at_utc": self.exported_at_utc,
            "formats": list(self.formats),
            "artifacts": [art.to_dict() for art in self.artifacts],
            "onnx_parity": (
                self.onnx_parity.to_dict() if self.onnx_parity is not None else None
            ),
            "warnings": list(self.warnings),
        }
        return canonical_json_sha256(payload, label="ExportReport")

    def to_dict(self) -> dict[str, Any]:
        """Serialize ``ExportReport`` to deterministic JSON-compatible primitives."""
        return {
            "bundle_format_version": self.bundle_format_version,
            "model_id": self.model_id,
            "architecture_name": self.architecture_name,
            "task_type": self.task_type,
            "architecture_hash": self.architecture_hash,
            "output_schema_hash": self.output_schema_hash,
            "preprocessing_hash": self.preprocessing_hash,
            "generation_id": self.generation_id,
            "exported_at_utc": self.exported_at_utc,
            "formats": list(self.formats),
            "artifacts": [art.to_dict() for art in self.artifacts],
            "onnx_parity": (
                self.onnx_parity.to_dict() if self.onnx_parity is not None else None
            ),
            "warnings": list(self.warnings),
            "manifest_hash": self.manifest_hash,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        bundle_dir: Path | None = None,
    ) -> ExportReport:
        """Deserialize and hash-verify an ``ExportReport`` dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMExportError(
                f"ExportReport payload must be Mapping, got {type(payload).__name__}."
            )
        allowed = {
            "bundle_format_version",
            "model_id",
            "architecture_name",
            "task_type",
            "architecture_hash",
            "output_schema_hash",
            "preprocessing_hash",
            "generation_id",
            "exported_at_utc",
            "formats",
            "artifacts",
            "onnx_parity",
            "warnings",
            "manifest_hash",
        }
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise UVMExportError(f"Unknown keys in ExportReport: {sorted(unknown)!r}.")
        if not payload.get("manifest_hash"):
            raise UVMExportError("Serialized ExportReport must include non-empty 'manifest_hash'.")
        raw_arts = payload.get("artifacts")
        if not isinstance(raw_arts, Sequence) or isinstance(raw_arts, (str, bytes)):
            raise UVMExportError("ExportReport.artifacts must be a sequence.")
        arts = tuple(ExportArtifact.from_dict(item) for item in raw_arts)
        raw_parity = payload.get("onnx_parity")
        parity_obj = ONNXParityReport.from_dict(raw_parity) if raw_parity is not None else None
        return cls(
            bundle_format_version=payload.get("bundle_format_version", -1),
            model_id=payload.get("model_id", ""),
            architecture_name=payload.get("architecture_name", ""),
            task_type=payload.get("task_type", ""),
            architecture_hash=payload.get("architecture_hash", ""),
            output_schema_hash=payload.get("output_schema_hash", ""),
            preprocessing_hash=payload.get("preprocessing_hash"),
            generation_id=payload.get("generation_id"),
            exported_at_utc=payload.get("exported_at_utc", ""),
            formats=tuple(payload.get("formats", ())),
            artifacts=arts,
            onnx_parity=parity_obj,
            warnings=tuple(payload.get("warnings", ())),
            bundle_dir=bundle_dir,
            manifest_hash=payload.get("manifest_hash", ""),
        )


__all__ = [
    "DEPLOYMENT_BUNDLE_FORMAT_VERSION",
    "SUPPORTED_BUNDLE_FORMAT_VERSIONS",
    "SUPPORTED_EXPORT_FORMATS",
    "ExportArtifact",
    "ExportConfig",
    "ExportFormat",
    "ExportReport",
    "ONNXParityReport",
    "compute_file_sha256",
    "validate_bundle_relpath",
    "validate_sha256_hex",
]
