"""Validated deployment bundle loading and backend reconstruction for ``uvm.inference``.

Purpose:
    Load and verify self-contained UVM deployment bundles (format version,
    manifest hash, artifact SHA-256 checksums, output schema, preprocessing
    spec, and ONNX parity report) and initialize either a native PyTorch
    ``UVMModule`` or an ONNX Runtime ``InferenceSession`` without importing
    ``uvm.training``, ``uvm.data``, or ``uvm.instances``.

Public Interfaces:
    - ``SUPPORTED_DEPLOY_ARCHITECTURES``
    - ``load_and_validate_bundle``
    - ``build_architecture_from_config``
    - ``load_native_inference_model``
    - ``load_onnx_inference_session``

Dependencies:
    ``collections.abc``, ``importlib``, ``pathlib``, ``typing``, ``torch``,
    ``uvm.architectures.*``, ``uvm.core.*``, ``uvm.export.*``,
    ``uvm.inference.contracts``, ``uvm.vision.core``.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch

from uvm.architectures import (
    UVMBackboneConfig,
    UVMClassifierConfig,
    UVMCounterConfig,
    UVMFCOSDetectorConfig,
    UVMMnistCNN,
    UVMRegressorConfig,
    UVMSegmenterConfig,
    build_backbone,
    build_classifier,
    build_counter,
    build_fcos_detector,
    build_regressor,
    build_segmenter,
)
from uvm.core.exceptions import UVMConfigError, UVMDeviceError, UVMExportError
from uvm.core.module import UVMModule
from uvm.core.schema import ClassVocabulary, OutputSchema, canonical_json_sha256
from uvm.core.specs import PreprocessingSpec
from uvm.export import (
    is_onnxruntime_available,
    load_deployment_bundle_metadata,
    load_portable_weights_pt,
    load_portable_weights_safetensors,
)
from uvm.inference.contracts import LoadedBundleMetadata
from uvm.tasks import (
    validate_vision_counting_schema,
    validate_vision_regression_schema,
    validate_vision_segmentation_schema,
)
from uvm.vision.core import VisionInputSpec

SUPPORTED_DEPLOY_ARCHITECTURES: tuple[str, ...] = (
    "uvm_mnist_cnn",
    "uvm_backbone",
    "uvm_classifier",
    "uvm_fcos_detector",
    "uvm_segmenter",
    "uvm_regressor",
    "uvm_counter",
)


def load_and_validate_bundle(bundle_dir: str | Path) -> LoadedBundleMetadata:
    """Validate bundle integrity/checksums and parse typed schema & preprocessing specs."""
    raw = load_deployment_bundle_metadata(bundle_dir)
    report = raw["export_report"]
    model_cfg = raw["model_config"]
    arch_cfg = raw["architecture_config"]

    arch_hash = canonical_json_sha256(arch_cfg, label="ArchitectureConfig")
    if arch_hash != report.architecture_hash:
        raise UVMExportError(
            f"architecture_config.json hash ({arch_hash}) mismatches "
            f"export_report.architecture_hash ({report.architecture_hash})."
        )

    out_schema = OutputSchema.from_dict(raw["output_schema"])
    if out_schema.schema_hash != report.output_schema_hash:
        raise UVMExportError(
            f"output_schema.json hash ({out_schema.schema_hash}) mismatches "
            f"export_report.output_schema_hash ({report.output_schema_hash})."
        )

    labels_dict = raw["labels"]
    vocab: ClassVocabulary | None = out_schema.vocabulary
    if labels_dict.get("classes"):
        parsed_vocab = ClassVocabulary.from_dict(labels_dict)
        if vocab is not None and parsed_vocab != vocab:
            raise UVMExportError("labels.json vocabulary mismatches output_schema.json vocabulary.")
        vocab = parsed_vocab

    preproc_raw = raw["preprocessing_config"]
    input_spec: VisionInputSpec | None = None
    if preproc_raw.get("present") is not False:
        preproc_spec = PreprocessingSpec.from_dict(preproc_raw)
        if (
            report.preprocessing_hash is not None
            and preproc_spec.spec_hash != report.preprocessing_hash
        ):
            raise UVMExportError(
                f"preprocessing_config.json hash ({preproc_spec.spec_hash}) mismatches "
                f"export_report.preprocessing_hash ({report.preprocessing_hash})."
            )
        input_spec = VisionInputSpec.from_preprocessing_spec(preproc_spec)

    if out_schema.task_type == "semantic_segmentation":
        validate_vision_segmentation_schema(out_schema)
    elif out_schema.task_type == "regression":
        validate_vision_regression_schema(out_schema)
    elif out_schema.task_type == "counting":
        validate_vision_counting_schema(out_schema)

    if model_cfg.get("architecture_name") not in SUPPORTED_DEPLOY_ARCHITECTURES:
        raise UVMExportError(
            f"Unsupported deployment architecture {model_cfg.get('architecture_name')!r}; "
            f"expected one of {SUPPORTED_DEPLOY_ARCHITECTURES}."
        )

    return LoadedBundleMetadata(
        export_report=report,
        model_config=model_cfg,
        architecture_config=arch_cfg,
        output_schema=out_schema,
        vocabulary=vocab,
        input_spec=input_spec,
        preprocessing_config=preproc_raw,
    )


def build_architecture_from_config(
    architecture_name: str,
    architecture_config: Mapping[str, Any],
    *,
    output_schema: OutputSchema,
    device: torch.device,
) -> UVMModule:
    """Reconstruct a ``UVMModule`` directly from deployment bundle configuration."""
    cfg_dict = dict(architecture_config)
    if architecture_name == "uvm_mnist_cnn":
        allowed = {"in_channels", "num_classes", "base_channels", "hidden_dim"}
        unknown = set(cfg_dict.keys()) - allowed
        if unknown:
            raise UVMConfigError(
                f"Unknown UVMMnistCNN architecture_config keys: {sorted(unknown)!r}."
            )
        model: UVMModule = UVMMnistCNN(**cfg_dict)
        model.to(device)
        return model
    if architecture_name == "uvm_backbone":
        return build_backbone(config=UVMBackboneConfig.from_dict(cfg_dict), device=device)
    if architecture_name == "uvm_classifier":
        if output_schema.task_type != "classification":
            raise UVMExportError(
                "uvm_classifier requires classification OutputSchema, "
                f"got {output_schema.task_type!r}."
            )
        cls_cfg = UVMClassifierConfig.from_dict(cfg_dict)
        if (
            output_schema.vocabulary is not None
            and cls_cfg.num_classes != output_schema.vocabulary.num_classes
        ):
            raise UVMExportError(
                f"uvm_classifier num_classes={cls_cfg.num_classes} mismatches "
                f"vocabulary num_classes={output_schema.vocabulary.num_classes}."
            )
        return build_classifier(config=cls_cfg, device=device)
    if architecture_name == "uvm_fcos_detector":
        if output_schema.task_type != "detection":
            raise UVMExportError(
                "uvm_fcos_detector requires detection OutputSchema, "
                f"got {output_schema.task_type!r}."
            )
        det_cfg = UVMFCOSDetectorConfig.from_dict(cfg_dict)
        if (
            output_schema.vocabulary is not None
            and det_cfg.num_classes != output_schema.vocabulary.num_classes
        ):
            raise UVMExportError(
                f"uvm_fcos_detector num_classes={det_cfg.num_classes} mismatches "
                f"vocabulary num_classes={output_schema.vocabulary.num_classes}."
            )
        return build_fcos_detector(config=det_cfg, device=device)
    if architecture_name == "uvm_segmenter":
        if output_schema.task_type != "semantic_segmentation":
            raise UVMExportError(
                "uvm_segmenter requires semantic_segmentation OutputSchema, "
                f"got {output_schema.task_type!r}."
            )
        seg_cfg = UVMSegmenterConfig.from_dict(cfg_dict)
        if output_schema.vocabulary is None:
            raise UVMExportError(
                "uvm_segmenter requires a non-None ClassVocabulary in OutputSchema."
            )
        if seg_cfg.num_classes != output_schema.vocabulary.num_classes:
            raise UVMExportError(
                f"uvm_segmenter num_classes={seg_cfg.num_classes} mismatches "
                f"vocabulary num_classes={output_schema.vocabulary.num_classes}."
            )
        return build_segmenter(config=seg_cfg, device=device)
    if architecture_name == "uvm_regressor":
        if output_schema.task_type != "regression":
            raise UVMExportError(
                "uvm_regressor requires regression OutputSchema, "
                f"got {output_schema.task_type!r}."
            )
        if output_schema.vocabulary is not None:
            raise UVMExportError("uvm_regressor requires OutputSchema.vocabulary to be None.")
        reg_cfg = UVMRegressorConfig.from_dict(cfg_dict)
        if reg_cfg.target_dim != len(output_schema.fields):
            raise UVMExportError(
                f"uvm_regressor target_dim={reg_cfg.target_dim} mismatches "
                f"OutputSchema fields length={len(output_schema.fields)}."
            )
        return build_regressor(config=reg_cfg, device=device)
    if architecture_name == "uvm_counter":
        if output_schema.task_type != "counting":
            raise UVMExportError(
                "uvm_counter requires counting OutputSchema, "
                f"got {output_schema.task_type!r}."
            )
        if output_schema.vocabulary is not None:
            raise UVMExportError("uvm_counter requires OutputSchema.vocabulary to be None.")
        cnt_cfg = UVMCounterConfig.from_dict(cfg_dict)
        return build_counter(config=cnt_cfg, device=device)
    raise UVMExportError(
        f"Unsupported architecture_name {architecture_name!r}; "
        f"expected one of {SUPPORTED_DEPLOY_ARCHITECTURES}."
    )


def load_native_inference_model(
    metadata: LoadedBundleMetadata,
    *,
    backend: Literal["pt", "safetensors"],
    device: torch.device,
) -> UVMModule:
    """Reconstruct architecture and load verified ``.pt`` or ``safetensors`` weights."""
    report = metadata.export_report
    assert report.bundle_dir is not None
    if backend not in report.formats:
        raise UVMExportError(
            f"Requested backend {backend!r} is not present in bundle formats {report.formats!r}."
        )
    model = build_architecture_from_config(
        report.architecture_name,
        metadata.architecture_config,
        output_schema=metadata.output_schema,
        device=device,
    )
    if backend == "pt":
        load_portable_weights_pt(
            report.bundle_dir / "artifacts/model_weights.pt",
            model,
            expected_architecture_hash=report.architecture_hash,
            expected_output_schema_hash=report.output_schema_hash,
            device=device,
            strict=True,
        )
    else:
        load_portable_weights_safetensors(
            report.bundle_dir / "artifacts/model_weights.safetensors",
            model,
            expected_architecture_hash=report.architecture_hash,
            expected_output_schema_hash=report.output_schema_hash,
            device=device,
            strict=True,
        )
    model.eval()
    return model


def load_onnx_inference_session(
    metadata: LoadedBundleMetadata,
    *,
    device: torch.device,
) -> Any:
    """Load and contract-check an ONNX Runtime CPU ``InferenceSession`` from a bundle."""
    report = metadata.export_report
    assert report.bundle_dir is not None
    if "onnx" not in report.formats:
        raise UVMExportError(
            f"Requested 'onnx' backend is not present in bundle formats {report.formats!r}."
        )
    if report.onnx_parity is None or not report.onnx_parity.passed:
        raise UVMExportError(
            "Cannot load ONNX backend: bundle does not contain a passing onnx_parity report."
        )
    if device.type != "cpu":
        raise UVMDeviceError(
            f"ONNX Runtime inference backend currently supports CPU only, got device {device}."
        )
    if not is_onnxruntime_available():
        raise UVMExportError(
            "Optional dependency 'onnxruntime' is required for ONNX inference. "
            "Install export extras (e.g. 'onnxruntime==1.21.1')."
        )

    ort_mod = importlib.import_module("onnxruntime")
    onnx_path = report.bundle_dir / "artifacts/model.onnx"
    session = ort_mod.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1:
        raise UVMExportError(f"Expected single ONNX input tensor, got {len(inputs)}.")
    expected_outs = 3 if report.task_type == "detection" else 1
    if len(outputs) != expected_outs:
        raise UVMExportError(
            f"ONNX output count {len(outputs)} mismatches expected {expected_outs} for "
            f"task_type={report.task_type!r}."
        )
    return session


__all__ = [
    "SUPPORTED_DEPLOY_ARCHITECTURES",
    "build_architecture_from_config",
    "load_and_validate_bundle",
    "load_native_inference_model",
    "load_onnx_inference_session",
]
