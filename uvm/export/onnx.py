"""ONNX export adapter and mandatory ONNX Runtime numerical parity gate.

Purpose:
    Export ``UVMModule`` architectures (including ``UVMClassifier``,
    ``UVMFCOSDetector``, and ``UVMMnistCNN``) to ONNX using an export-only
    ``torch.nn.Module`` shim strictly isolated inside ``uvm.export.onnx``, and
    verify every exported ONNX graph with ``onnxruntime`` before publishing.

Public Interfaces:
    - ``is_onnx_available``
    - ``is_onnxruntime_available``
    - ``get_onnx_versions``
    - ``infer_onnx_dummy_input_shape``
    - ``verify_onnx_parity``
    - ``export_onnx_model``

Dependencies:
    ``importlib``, ``importlib.util``, ``os``, ``pathlib``, ``tempfile``,
    ``typing``, ``numpy``, ``torch``, ``uvm.core.*``, ``uvm.export.contracts``.
    Optional runtime dependencies: ``onnx``, ``onnxruntime``.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uvm.core.exceptions import UVMConfigError, UVMExportError
from uvm.core.module import UVMModule
from uvm.core.schema import validate_finite_float, validate_positive_int
from uvm.core.specs import ModelSpec
from uvm.export.contracts import ONNXParityReport


def is_onnx_available() -> bool:
    """Return ``True`` when the optional ``onnx`` package is importable."""
    return importlib.util.find_spec("onnx") is not None


def is_onnxruntime_available() -> bool:
    """Return ``True`` when the optional ``onnxruntime`` package is importable."""
    return importlib.util.find_spec("onnxruntime") is not None


def get_onnx_versions() -> tuple[str, str]:
    """Return ``(onnx.__version__, onnxruntime.__version__)`` or raise ``UVMExportError``."""
    if not is_onnx_available() or not is_onnxruntime_available():
        missing = [
            pkg
            for pkg, ok in (
                ("onnx", is_onnx_available()),
                ("onnxruntime", is_onnxruntime_available()),
            )
            if not ok
        ]
        raise UVMExportError(
            f"Optional ONNX export dependencies missing: {missing!r}. "
            "Install export extras (e.g. 'onnx==1.23.2', 'onnxruntime==1.21.1')."
        )
    onnx_mod = importlib.import_module("onnx")
    ort_mod = importlib.import_module("onnxruntime")
    return str(onnx_mod.__version__), str(ort_mod.__version__)


def _extract_raw_outputs(raw: Any) -> tuple[tuple[torch.Tensor, ...], tuple[str, ...]]:
    """Normalize single-tensor or FCOS detector outputs into ``(tensors, names)``."""
    if isinstance(raw, torch.Tensor):
        return (raw,), ("logits",)
    if (
        hasattr(raw, "cls_logits")
        and hasattr(raw, "reg_preds")
        and hasattr(raw, "ctr_logits")
    ):
        return (
            (raw.cls_logits, raw.reg_preds, raw.ctr_logits),
            ("cls_logits", "reg_preds", "ctr_logits"),
        )
    raise UVMExportError(
        f"Unsupported model forward output type for ONNX export: {type(raw).__name__}."
    )


class _UVMModuleONNXAdapter(torch.nn.Module):
    """Export-only ``torch.nn.Module`` shim wrapping a ``UVMModule`` for ONNX tracing."""

    def __init__(self, uvm_model: UVMModule) -> None:
        super().__init__()
        self._uvm_model = uvm_model
        for name, param in uvm_model.named_parameters():
            safe_name = name.replace(".", "__")
            self.register_parameter(
                safe_name,
                torch.nn.Parameter(param.data, requires_grad=False),
            )
        for name, buf in uvm_model.named_buffers():
            safe_name = name.replace(".", "__")
            self.register_buffer(safe_name, buf)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        m = self._uvm_model
        if (
            hasattr(m, "backbone")
            and hasattr(m, "neck")
            and hasattr(m, "cls_tower")
            and hasattr(m, "reg_tower")
            and hasattr(m, "cls_logits_head")
            and hasattr(m, "reg_offsets_head")
            and hasattr(m, "ctr_logits_head")
            and hasattr(m, "level_scales")
            and hasattr(m, "_positive_distances")
            and hasattr(m, "config")
        ):
            return self._forward_fcos(x)
        raw = m.forward(x)
        tensors, _ = _extract_raw_outputs(raw)
        return tensors[0] if len(tensors) == 1 else tensors

    def _forward_fcos(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m: Any = self._uvm_model
        stage_feats = m.backbone(x)
        pyramid = m.neck(stage_feats)
        cls_chunks: list[torch.Tensor] = []
        reg_chunks: list[torch.Tensor] = []
        ctr_chunks: list[torch.Tensor] = []
        for lvl_idx, (feat_name, stride) in enumerate(
            zip(m.config.neck.out_feature_names, m.config.strides, strict=True)
        ):
            lvl_feat = pyramid[feat_name]
            cls_feat = m.cls_tower(lvl_feat)
            reg_feat = m.reg_tower(lvl_feat)
            cls_map = m.cls_logits_head(cls_feat)
            reg_raw = m.reg_offsets_head(reg_feat)
            ctr_map = m.ctr_logits_head(reg_feat)
            reg_pos = m._positive_distances(reg_raw, m.level_scales.data[lvl_idx], stride)
            cls_chunks.append(
                cls_map.permute(0, 2, 3, 1).reshape(x.shape[0], -1, m.config.num_classes)
            )
            reg_chunks.append(reg_pos.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 4))
            ctr_chunks.append(ctr_map.permute(0, 2, 3, 1).reshape(x.shape[0], -1))
        return (
            torch.cat(cls_chunks, dim=1),
            torch.cat(reg_chunks, dim=1),
            torch.cat(ctr_chunks, dim=1),
        )


def infer_onnx_dummy_input_shape(
    model: UVMModule,
    *,
    model_spec: ModelSpec | None = None,
    input_size_hw: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Infer deterministic ``(1, C, H, W)`` CPU dummy input shape for ``model``."""
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be UVMModule, got {type(model).__name__}.")

    in_channels: int | None = None
    min_hw: tuple[int, int] | None = None

    cfg = getattr(model, "config", None)
    if cfg is not None:
        bb = getattr(cfg, "backbone", cfg)
        if hasattr(bb, "in_channels"):
            in_channels = int(bb.in_channels)
        if hasattr(bb, "min_input_size") and hasattr(bb, "max_stride"):
            min_sz = int(bb.min_input_size)
            stride = int(bb.max_stride)
            side = max(min_sz, stride * 2)
            if side % stride != 0:
                side = ((side // stride) + 1) * stride
            min_hw = (side, side)
    elif hasattr(model, "in_channels"):
        in_channels = int(model.in_channels)
        min_hw = (28, 28)

    if in_channels is None and model_spec is not None and model_spec.preprocessing_spec is not None:
        raw_c = model_spec.preprocessing_spec.params.get("num_channels")
        if isinstance(raw_c, int) and not isinstance(raw_c, bool):
            in_channels = int(raw_c)
    if in_channels is None:
        in_channels = 3

    if input_size_hw is not None:
        h_val = validate_positive_int(input_size_hw[0], "input_size_hw[0]")
        w_val = validate_positive_int(input_size_hw[1], "input_size_hw[1]")
        hw = (h_val, w_val)
    elif min_hw is not None:
        hw = min_hw
    else:
        hw = (64, 64)

    return (1, in_channels, hw[0], hw[1])


def verify_onnx_parity(
    onnx_path: str | Path,
    model: UVMModule,
    *,
    dummy_input: torch.Tensor,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    opset_version: int = 17,
    dynamic_batch: bool = True,
    output_names: tuple[str, ...] | None = None,
) -> ONNXParityReport:
    """Validate an exported ONNX file against native ``model`` via ONNX Runtime."""
    onnx_ver, ort_ver = get_onnx_versions()
    onnx_mod = importlib.import_module("onnx")
    ort_mod = importlib.import_module("onnxruntime")

    atol_v = validate_finite_float(atol, "atol", min_value=0.0, strictly_greater=True)
    rtol_v = validate_finite_float(rtol, "rtol", min_value=0.0, strictly_greater=True)

    target = Path(onnx_path)
    if not target.is_file():
        raise UVMExportError(f"ONNX file not found for parity verification: {target}")

    try:
        onnx_model = onnx_mod.load(str(target))
        onnx_mod.checker.check_model(onnx_model)
    except Exception as exc:
        raise UVMExportError(f"ONNX model structural check failed for {target}: {exc}") from exc

    try:
        session = ort_mod.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise UVMExportError(f"Failed to load ONNX Runtime session for {target}: {exc}") from exc

    ort_inputs = session.get_inputs()
    if len(ort_inputs) != 1:
        raise UVMExportError(
            f"Expected single ONNX input tensor, got {len(ort_inputs)} inputs."
        )
    input_name = ort_inputs[0].name

    test_batches = [dummy_input]
    if dynamic_batch:
        gen = torch.Generator(device="cpu").manual_seed(12345)
        batch2 = torch.randn(
            (2, *dummy_input.shape[1:]),
            dtype=dummy_input.dtype,
            device="cpu",
            generator=gen,
        )
        test_batches.append(batch2)

    was_training = model.training
    model.eval()
    max_abs = 0.0
    max_rel = 0.0
    first_shapes: tuple[tuple[int, ...], ...] = ()
    resolved_names: tuple[str, ...] = output_names or ()

    try:
        with torch.no_grad():
            for batch_idx, inp in enumerate(test_batches):
                native_raw = model.forward(inp)
                native_tensors, inferred_names = _extract_raw_outputs(native_raw)
                if not resolved_names:
                    resolved_names = inferred_names

                ort_outs = session.run(None, {input_name: inp.detach().cpu().numpy()})
                if len(ort_outs) != len(native_tensors):
                    raise UVMExportError(
                        f"ONNX Runtime output count ({len(ort_outs)}) mismatches native "
                        f"output count ({len(native_tensors)})."
                    )
                if batch_idx == 0:
                    first_shapes = tuple(tuple(int(d) for d in t.shape) for t in native_tensors)

                for out_idx, (nat_t, ort_arr) in enumerate(
                    zip(native_tensors, ort_outs, strict=True)
                ):
                    out_label = (
                        resolved_names[out_idx]
                        if out_idx < len(resolved_names)
                        else f"output_{out_idx}"
                    )
                    nat_np = nat_t.detach().cpu().numpy()
                    if not np.isfinite(nat_np).all():
                        raise UVMExportError(
                            f"Native UVM output {out_label!r} contains non-finite values."
                        )
                    if not np.isfinite(ort_arr).all():
                        raise UVMExportError(
                            f"ONNX Runtime output {out_label!r} contains non-finite values."
                        )
                    if tuple(ort_arr.shape) != tuple(nat_np.shape):
                        raise UVMExportError(
                            f"ONNX output {out_label!r} shape mismatch: ORT={tuple(ort_arr.shape)} "
                            f"vs native={tuple(nat_np.shape)}."
                        )
                    if not np.issubdtype(ort_arr.dtype, np.floating):
                        raise UVMExportError(
                            f"ONNX output {out_label!r} has non-floating dtype {ort_arr.dtype}."
                        )

                    diff = np.abs(ort_arr.astype(np.float64) - nat_np.astype(np.float64))
                    cur_abs = float(np.max(diff)) if diff.size > 0 else 0.0
                    denom = np.maximum(np.abs(nat_np.astype(np.float64)), 1e-12)
                    cur_rel = float(np.max(diff / denom)) if diff.size > 0 else 0.0
                    max_abs = max(max_abs, cur_abs)
                    max_rel = max(max_rel, cur_rel)

                    if not np.allclose(ort_arr, nat_np, rtol=rtol_v, atol=atol_v):
                        raise UVMExportError(
                            f"ONNX numerical parity failed for {out_label!r} "
                            f"(batch={inp.shape[0]}): "
                            f"max_abs_diff={cur_abs:.3e} (atol={atol_v:.3e}), "
                            f"max_rel_diff={cur_rel:.3e} (rtol={rtol_v:.3e})."
                        )
    finally:
        model.train(was_training)

    return ONNXParityReport(
        passed=True,
        opset_version=opset_version,
        dynamic_batch=dynamic_batch,
        input_shape=tuple(int(d) for d in dummy_input.shape),
        output_names=resolved_names,
        output_shapes=first_shapes,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        atol=atol_v,
        rtol=rtol_v,
        onnx_version=onnx_ver,
        onnxruntime_version=ort_ver,
    )


@contextmanager
def _onnx_export_op_shims() -> Any:
    """Temporarily map UVM's unfold-based conv2d/max_pool2d to ONNX-traceable ops.

    UVM's native ``conv2d`` and ``max_pool2d`` use ``Tensor.unfold`` with dynamic
    zero-padding, which PyTorch's TorchScript ONNX exporter cannot trace under dynamic
    batch dimensions. Scoping this shim strictly to ``torch.onnx.export()`` emits
    standard ``onnx::Conv`` and ``onnx::MaxPool`` nodes without modifying ``uvm.ops``,
    ``uvm.layers``, or ``uvm.architectures``, while ``verify_onnx_parity()``
    independently validates numerical equivalence against the unshimmed native ops.
    """
    import torch.nn.functional as F  # noqa: N812

    conv_mod: Any = importlib.import_module("uvm.layers.conv")
    pool_mod: Any = importlib.import_module("uvm.layers.pooling")

    orig_conv2d = conv_mod.conv2d
    orig_max_pool2d = pool_mod.max_pool2d

    def _onnx_conv2d(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
    ) -> torch.Tensor:
        return F.conv2d(
            x,
            weight,
            bias=bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

    def _onnx_max_pool2d(
        x: torch.Tensor,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=kernel_size, stride=stride, padding=padding)

    conv_mod.conv2d = _onnx_conv2d
    pool_mod.max_pool2d = _onnx_max_pool2d
    try:
        yield
    finally:
        conv_mod.conv2d = orig_conv2d
        pool_mod.max_pool2d = orig_max_pool2d


def export_onnx_model(
    model: UVMModule,
    output_path: str | Path,
    *,
    model_spec: ModelSpec | None = None,
    opset_version: int = 17,
    dynamic_batch: bool = True,
    input_size_hw: tuple[int, int] | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> ONNXParityReport:
    """Atomically export ``model`` to ONNX and enforce mandatory ONNX Runtime parity."""
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be UVMModule, got {type(model).__name__}.")
    if not isinstance(dynamic_batch, bool):
        raise UVMConfigError("dynamic_batch must be a bool.")
    opset = validate_positive_int(opset_version, "opset_version")
    if opset < 11:
        raise UVMConfigError(f"opset_version must be >= 11, got {opset}.")
    _ = get_onnx_versions()

    ref_param = next(model.parameters(), None)
    if ref_param is not None and ref_param.device.type != "cpu":
        raise UVMExportError(
            f"ONNX export currently supports CPU models only (got device {ref_param.device}); "
            "move the model to CPU before exporting."
        )
    model_dtype = ref_param.dtype if ref_param is not None else torch.float32
    if model_dtype != torch.float32:
        raise UVMExportError(
            f"ONNX export currently supports float32 models only (got {model_dtype})."
        )

    in_shape = infer_onnx_dummy_input_shape(
        model, model_spec=model_spec, input_size_hw=input_size_hw
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    dummy_input = torch.randn(in_shape, dtype=torch.float32, device="cpu", generator=gen)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            sample_raw = model.forward(dummy_input)
        _, out_names = _extract_raw_outputs(sample_raw)
    finally:
        model.train(was_training)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_model_", suffix=".onnx", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}}
        for out_name in out_names:
            dynamic_axes[out_name] = {0: "batch"}

    adapter = _UVMModuleONNXAdapter(model)
    adapter.eval()
    model.eval()
    saved_req_grad = [(p.data, bool(p.data.requires_grad)) for p in model.parameters()]
    try:
        for t_param, _ in saved_req_grad:
            t_param.requires_grad_(False)
        with torch.no_grad(), _onnx_export_op_shims():
            torch.onnx.export(
                adapter,
                (dummy_input,),
                str(tmp_path),
                input_names=["input"],
                output_names=list(out_names),
                opset_version=opset,
                dynamo=False,
                external_data=False,
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
            )
        parity = verify_onnx_parity(
            tmp_path,
            model,
            dummy_input=dummy_input,
            atol=atol,
            rtol=rtol,
            opset_version=opset,
            dynamic_batch=dynamic_batch,
            output_names=out_names,
        )
        os.replace(tmp_path, target)
        return parity
    except Exception:
        tmp_path.unlink(missing_ok=True)
        Path(f"{tmp_path}.data").unlink(missing_ok=True)
        raise
    finally:
        for t_param, orig_rg in saved_req_grad:
            t_param.requires_grad_(orig_rg)
        model.train(was_training)


__all__ = [
    "export_onnx_model",
    "get_onnx_versions",
    "infer_onnx_dummy_input_shape",
    "is_onnx_available",
    "is_onnxruntime_available",
    "verify_onnx_parity",
]
