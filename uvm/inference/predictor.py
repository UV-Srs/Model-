"""Standalone ``DeployedPredictor`` for UVM Deploy v0.1 inference bundles.

Purpose:
    Execute validated classification and FCOS object-detection inference from
    exported deployment bundles using either native PyTorch (``.pt`` /
    ``safetensors``) or ONNX Runtime (``.onnx``), independently of
    ``uvm.training``, ``uvm.data``, and ``uvm.instances``.

Public Interfaces:
    - ``DeployedPredictor``

Dependencies:
    ``pathlib``, ``types``, ``typing``, ``torch``, ``uvm.core.*``,
    ``uvm.inference.*``, ``uvm.vision.inputs``.

Thread Safety Note:
    Native inference executes UVM's unshimmed ``uvm.layers`` directly and never
    activates ``uvm.export.onnx._onnx_export_op_shims()``. Do not run native
    inference concurrently in the same process with ``export_onnx_model()``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError, UVMExportError
from uvm.core.module import UVMModule
from uvm.core.schema import unfreeze_to_json
from uvm.inference.contracts import (
    ClassificationInferenceOutput,
    CountingPrediction,
    DetectionInferenceOutput,
    InferenceBackendKind,
    InferenceConfig,
    LoadedBundleMetadata,
    RegressionPrediction,
    SegmentationPrediction,
    TargetNormalization,
)
from uvm.inference.loader import (
    load_and_validate_bundle,
    load_native_inference_model,
    load_onnx_inference_session,
)
from uvm.inference.postprocessing import (
    postprocess_classification,
    postprocess_counting,
    postprocess_fcos_detection,
    postprocess_regression,
    postprocess_segmentation,
)
from uvm.inference.preprocessing import prepare_inference_inputs
from uvm.vision.inputs import VisionImage, VisionImageBatch


class DeployedPredictor:
    """Standalone, lifecycle-managed predictor backed by a validated deployment bundle."""

    def __init__(
        self,
        *,
        metadata: LoadedBundleMetadata,
        config: InferenceConfig,
        device: torch.device,
        native_model: UVMModule | None,
        ort_session: Any | None,
    ) -> None:
        self._metadata = metadata
        self._config = config
        self._device = device
        self._native_model = native_model
        self._ort_session = ort_session
        self._closed = False

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        *,
        config: InferenceConfig | None = None,
    ) -> DeployedPredictor:
        """Load and validate an exported deployment bundle into a ready predictor."""
        cfg = InferenceConfig() if config is None else config
        if not isinstance(cfg, InferenceConfig):
            raise UVMConfigError(f"config must be InferenceConfig, got {type(cfg).__name__}.")

        metadata = load_and_validate_bundle(bundle_dir)
        target_dev = (
            torch.device("cpu")
            if cfg.backend == "onnx" and cfg.device is None
            else resolve_device(cfg.device)
        )

        native_model: UVMModule | None = None
        ort_session: Any | None = None
        if cfg.backend in ("pt", "safetensors"):
            native_model = load_native_inference_model(
                metadata, backend=cfg.backend, device=target_dev
            )
        else:
            ort_session = load_onnx_inference_session(metadata, device=target_dev)

        return cls(
            metadata=metadata,
            config=cfg,
            device=target_dev,
            native_model=native_model,
            ort_session=ort_session,
        )

    @property
    def metadata(self) -> LoadedBundleMetadata:
        return self._metadata

    @property
    def config(self) -> InferenceConfig:
        return self._config

    @property
    def backend(self) -> InferenceBackendKind:
        return self._config.backend

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def task_type(self) -> str:
        return self._metadata.export_report.task_type

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise UVMConfigError("DeployedPredictor has been closed and cannot run inference.")

    def _resolved_target_hw(self) -> tuple[int, int] | None:
        if self._config.target_size_hw is not None:
            return self._config.target_size_hw
        if self._config.backend == "onnx" and self._metadata.export_report.onnx_parity is not None:
            in_shape = self._metadata.export_report.onnx_parity.input_shape
            if len(in_shape) == 4:
                return (int(in_shape[2]), int(in_shape[3]))
        return None

    def _regression_normalization(self) -> TargetNormalization | None:
        raw_norm = self._metadata.output_schema.metadata.get("target_normalization")
        if raw_norm is None:
            return None
        return TargetNormalization.from_dict(
            unfreeze_to_json(raw_norm, "OutputSchema.metadata.target_normalization")
        )

    def _counting_unit(self) -> str:
        schema = self._metadata.output_schema
        return str(schema.units.get("count", schema.metadata.get("unit", "objects")))

    def predict(
        self,
        inputs: torch.Tensor | VisionImage | VisionImageBatch,
    ) -> (
        ClassificationInferenceOutput
        | DetectionInferenceOutput
        | SegmentationPrediction
        | RegressionPrediction
        | CountingPrediction
    ):
        """Run preprocessing, backend forward pass, and task postprocessing."""
        self._require_open()
        pre = prepare_inference_inputs(
            inputs,
            input_spec=self._metadata.input_spec,
            target_size_hw=self._resolved_target_hw(),
            expected_dtype=torch.float32,
            target_device=self._device,
        )
        canvas_hw = (int(pre.tensor.shape[2]), int(pre.tensor.shape[3]))

        if self._native_model is not None:
            self._native_model.eval()
            with torch.no_grad():
                raw = self._native_model.forward(pre.tensor)
            if self.task_type == "classification":
                if not isinstance(raw, torch.Tensor):
                    raise UVMExportError(
                        f"Expected tensor logits for classification, got {type(raw).__name__}."
                    )
                return postprocess_classification(raw, vocabulary=self._metadata.vocabulary)
            if self.task_type == "detection":
                return postprocess_fcos_detection(
                    raw.cls_logits,
                    raw.reg_preds,
                    raw.ctr_logits,
                    canvas_size_hw=canvas_hw,
                    original_sizes_hw=pre.original_sizes_hw,
                    valid_regions=pre.valid_regions,
                    scale_factors_yx=pre.scale_factors_yx,
                    vocabulary=self._metadata.vocabulary,
                    score_threshold=self._config.score_threshold,
                    iou_threshold=self._config.iou_threshold,
                    pre_nms_topk=self._config.pre_nms_topk,
                    max_detections=self._config.max_detections,
                    strides=tuple(int(s) for s in raw.strides),
                )
            if self.task_type == "semantic_segmentation":
                if not isinstance(raw, torch.Tensor):
                    raise UVMExportError(
                        f"Expected tensor logits for segmentation, got {type(raw).__name__}."
                    )
                return postprocess_segmentation(
                    raw,
                    vocabulary=self._metadata.vocabulary,
                    valid_regions=pre.valid_regions,
                    original_sizes_hw=pre.original_sizes_hw,
                )
            if self.task_type == "regression":
                if not isinstance(raw, torch.Tensor):
                    raise UVMExportError(
                        f"Expected tensor outputs for regression, got {type(raw).__name__}."
                    )
                return postprocess_regression(
                    raw,
                    target_names=self._metadata.output_schema.fields,
                    units=self._metadata.output_schema.units,
                    target_normalization=self._regression_normalization(),
                )
            if self.task_type == "counting":
                if not isinstance(raw, torch.Tensor):
                    raise UVMExportError(
                        f"Expected tensor outputs for counting, got {type(raw).__name__}."
                    )
                return postprocess_counting(raw, unit=self._counting_unit())
            raise UVMExportError(f"Unsupported inference task_type {self.task_type!r}.")

        assert self._ort_session is not None
        input_name = self._ort_session.get_inputs()[0].name
        ort_outs = self._ort_session.run(None, {input_name: pre.tensor.cpu().numpy()})
        if self.task_type == "classification":
            logits_t = torch.from_numpy(ort_outs[0]).to(dtype=torch.float32)
            return postprocess_classification(logits_t, vocabulary=self._metadata.vocabulary)
        if self.task_type == "detection":
            cls_t = torch.from_numpy(ort_outs[0]).to(dtype=torch.float32)
            reg_t = torch.from_numpy(ort_outs[1]).to(dtype=torch.float32)
            ctr_t = torch.from_numpy(ort_outs[2]).to(dtype=torch.float32)
            strides = tuple(
                int(s)
                for s in self._metadata.architecture_config.get("strides", (8, 16, 32))
            )
            return postprocess_fcos_detection(
                cls_t,
                reg_t,
                ctr_t,
                canvas_size_hw=canvas_hw,
                original_sizes_hw=pre.original_sizes_hw,
                valid_regions=pre.valid_regions,
                scale_factors_yx=pre.scale_factors_yx,
                vocabulary=self._metadata.vocabulary,
                score_threshold=self._config.score_threshold,
                iou_threshold=self._config.iou_threshold,
                pre_nms_topk=self._config.pre_nms_topk,
                max_detections=self._config.max_detections,
                strides=strides,
            )
        if self.task_type == "semantic_segmentation":
            seg_t = torch.from_numpy(ort_outs[0]).to(dtype=torch.float32)
            return postprocess_segmentation(
                seg_t,
                vocabulary=self._metadata.vocabulary,
                valid_regions=pre.valid_regions,
                original_sizes_hw=pre.original_sizes_hw,
            )
        if self.task_type == "regression":
            reg_out = torch.from_numpy(ort_outs[0]).to(dtype=torch.float32)
            return postprocess_regression(
                reg_out,
                target_names=self._metadata.output_schema.fields,
                units=self._metadata.output_schema.units,
                target_normalization=self._regression_normalization(),
            )
        if self.task_type == "counting":
            cnt_out = torch.from_numpy(ort_outs[0]).to(dtype=torch.float32)
            return postprocess_counting(cnt_out, unit=self._counting_unit())
        raise UVMExportError(f"Unsupported inference task_type {self.task_type!r}.")

    def close(self) -> None:
        """Release model and ONNX Runtime session resources idempotently."""
        self._native_model = None
        self._ort_session = None
        self._closed = True

    def __enter__(self) -> DeployedPredictor:
        self._require_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = ["DeployedPredictor"]
