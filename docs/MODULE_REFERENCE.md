# UVM — Module Reference (`UVM Core v0.2` — `v0.2.0`)

This document describes **only implemented modules** present in `UVM Core v0.2`. All neural engine operations execute on PyTorch tensors and `torch.autograd` (no custom UVM tensor engine or custom autograd engine exists yet).

---

## 1. `uvm.core` — Foundation Runtime

### `uvm/core/exceptions.py`
- **Purpose:** Centralized typed exception hierarchy for fail-loud validation.
- **Public Interfaces:** `UVMError` (base), `UVMConfigError`, `UVMShapeError`, `UVMDataValidationError`, `UVMDeviceError`, `UVMCheckpointError`, `UVMExportError`, `UVMNumericalError`.
- **Dependencies:** Standard library only (`from __future__ import annotations`).
- **Known Limitations:** None.

### `uvm/core/device.py`
- **Purpose:** Centralized CPU/CUDA device resolution, CUDA memory telemetry, model/tensor consistency checks, and OOM-safe device transfers.
- **Public Interfaces:**
  - `is_cuda_available() -> bool`
  - `normalize_device(device) -> torch.device`, `devices_match(lhs, rhs) -> bool`
  - `resolve_device(device=None, *, allow_cpu_fallback=False) -> torch.device`
  - `get_device_info(device=None) -> dict[str, Any]`
  - `get_cuda_memory_stats(device=None) -> dict[str, int]`, `reset_cuda_peak_memory_stats(device=None)`, `empty_cuda_cache()`
  - `ensure_same_device(*tensors) -> torch.device`
  - `get_module_device(module)`, `ensure_module_device(module, expected_device=None)`, `ensure_model_and_tensors_on_same_device(module, *tensors)`
  - `move_to_device(obj, device=None, *, non_blocking=False)`, `move_batch_to_device(batch, device=None, *, non_blocking=False)` (recursively transfers tensors inside nested `Mapping`/`list`/`tuple`/`namedtuple` containers)
- **Inputs/Outputs & Behavior:** `None` or `"auto"` selects CUDA if available else CPU; explicit `"cuda[:idx]"` raises `UVMDeviceError` when unavailable unless `allow_cpu_fallback=True`.
- **Error Conditions:** Raises `UVMDeviceError` on empty/malformed device strings, unavailable CUDA, out-of-range CUDA index, unsupported device types (e.g., MPS not yet supported), mixed-device models, cross-tensor/module mismatches, or CUDA OOM failures.
- **Dependencies:** `platform`, `torch`, `uvm.core.exceptions`.
- **Known Limitations:** Only `"cpu"` and `"cuda"` device types are supported; MPS/XPU are rejected explicitly.

### `uvm/core/parameter.py`
- **Purpose:** Own trainable parameter tensors independently of `torch.nn.Parameter`.
- **Public Interface (`UVMParameter`):**
  - `__init__(data: torch.Tensor, requires_grad: bool = True)`
  - Properties: `.data` (getter/setter), `.grad` (getter/setter), `.requires_grad` (getter/setter), `.shape`, `.dtype`, `.device`
  - Methods: `numel() -> int`, `zero_grad(set_to_none: bool = True) -> None`, `to(device=None, dtype=None, non_blocking=False) -> UVMParameter`
- **Behavior:** Wraps a leaf `torch.Tensor` (detaching if non-leaf) and tracks gradients via `torch.autograd`. `.to(...)` returns `self` unchanged on no-op target device/dtype and wraps CUDA OOM failures in `UVMDeviceError`.
- **Error Conditions:** Raises `UVMConfigError` for non-tensor inputs or non-floating dtypes when `requires_grad=True`.
- **Known Limitations:** Relies on `torch.Tensor.grad` / PyTorch autograd in `v0.1.0`.

### `uvm/core/module.py`
- **Purpose:** Hierarchical module container independent of `torch.nn.Module`.
- **Public Interface (`UVMModule`):**
  - Registration: `register_parameter(name, param)`, `register_buffer(name, tensor)`, `add_module(name, module)`
  - Traversal: `parameters(recurse=True)`, `named_parameters(prefix="", recurse=True)`, `buffers(recurse=True)`, `named_buffers(...)`, `children()`, `modules()`, `named_modules(...)`, `count_parameters(only_trainable=False)`
  - Lifecycle: `train(mode=True)`, `eval()`, `zero_grad(set_to_none=True)`, `to(device=None, dtype=None)`, `forward(*args, **kwargs)`, `__call__(*args, **kwargs)`
  - Serialization: `state_dict() -> dict[str, torch.Tensor]`, `load_state_dict(state_dict, strict=True) -> tuple[list[str], list[str]]`
- **Error Conditions:** Raises `UVMConfigError` if `torch.nn.Module` or `torch.nn.Parameter` is assigned, or on invalid attribute names; raises `UVMCheckpointError` on strict key mismatches or tensor shape mismatches during `load_state_dict`.
- **Dependencies:** `torch`, `uvm.core.device`, `uvm.core.exceptions`, `uvm.core.parameter`.
- **Known Limitations:** `load_state_dict` buffer matching uses object identity (`v is buf`) against `named_buffers()`, which assumes distinct buffer objects across submodules.

### `uvm/core/contracts.py` & `uvm/core/sampling.py`
- **Purpose:** Lower-tier structural task protocol (decoupling `uvm.training` from future `uvm.tasks`) and deterministic, isolated epoch-aware sampling/collation utilities.
- **Public Interfaces (`uvm.core`):**
  - `LOSS_REDUCTION_MODES`, `TaskStepResult(loss, batch_size, primary_metric=None, metrics=..., loss_reduction="mean")`, `TaskEvalResult(loss, primary_metric_name, primary_metric_value, metrics=..., details=None)`, `TrainableTaskProtocol` (`task_name`, `move_batch_to_device`, `train_step`, `evaluate`).
  - `DeterministicEpochSampler(num_samples, *, shuffle=True, seed=0, epoch=0, drop_last=False)`, `collate_batch(samples)`, `DeterministicBatchLoader(...)`.
- **Error Conditions:** Raises `UVMConfigError` / `UVMNumericalError` on invalid task step/eval results or missing explicit shuffle seed, and `UVMCheckpointError` on sampler `state_dict` mismatches.

### `uvm/core/reproducibility.py` & `uvm/core/identity.py`
- **Purpose:** Deterministic RNG seeding, RNG snapshot/restore, isolated generators, epoch shuffling, experiment metadata capture, and collision-free model identifiers.
- **Public Interfaces:**
  - `set_seed(seed: int, deterministic: bool | None = None) -> int`
  - `get_rng_state() -> dict[str, Any]` (`weights_only=True` compatible `ByteTensor` + primitive lists)
  - `set_rng_state(state, *, allow_partial_cuda_restore: bool = False) -> dict[str, bool]` (raises `UVMDeviceError` on CUDA RNG mismatch unless `allow_partial_cuda_restore=True`)
  - `create_generator(seed, device=None) -> torch.Generator`, `deterministic_shuffle_indices(num_samples, *, seed=None, epoch=0, ...)`
  - `normalize_experiment_config(config)`, `compute_experiment_config_hash(config)`, `capture_reproducibility_metadata(...)`, `REPRODUCIBILITY_LIMITATIONS`
  - `generate_model_id(task: str, architecture: str) -> str` -> `uvm_<task>_<arch>_<YYYYMMDD_HHMMSS>_<8hex>`.
- **Error Conditions:** Raises `UVMConfigError` for invalid seeds, non-JSON configs, or malformed RNG state; raises `UVMDeviceError` when CUDA RNG state cannot be restored and partial restore is disallowed.

---

## 2. `uvm.ops` — Stateless Differentiable Operations

All functions in `uvm.ops` are stateless, validate types/shapes/devices upfront, and rely on `torch.autograd` for backward propagation in `v0.1.0`.

| Function | Signature & Shapes | Mathematical Behavior | Errors Raised |
| :--- | :--- | :--- | :--- |
| `linear` | `(x: (..., in), weight: (out, in), bias: (out,) \| None) -> (..., out)` | $y = x W^\top + b$ via `torch.matmul` | `UVMConfigError`, `UVMShapeError`, `UVMDeviceError` |
| `conv2d` | `(x: (N, C_in, H, W), weight: (C_out, C_in/g, kH, kW), bias, stride, padding, dilation, groups) -> (N, C_out, H_out, W_out)` | Explicit zero-padding + `Tensor.unfold` `im2col` + grouped `torch.matmul` | `UVMConfigError`, `UVMShapeError`, `UVMDeviceError` |
| `relu` | `(x: (*)) -> (*)` | $\max(0, x)$ via `torch.clamp_min(x, 0)` | `UVMConfigError` |
| `leaky_relu` | `(x: (*), negative_slope=0.01) -> (*)` | $\max(0, x) + s \min(0, x)$ | `UVMConfigError` |
| `silu` | `(x: (*)) -> (*)` | $x \cdot \sigma(x)$ | `UVMConfigError` |
| `gelu` | `(x: (*)) -> (*)` | $0.5 x (1 + \text{erf}(x / \sqrt{2}))$ | `UVMConfigError` |
| `batch_norm2d` | `(x: (N, C, H, W), running_mean, running_var, weight, bias, training, momentum, eps) -> (N, C, H, W)` | Channel-wise `(N, H, W)` normalization (Bessel running var update in train) | `UVMConfigError`, `UVMShapeError`, `UVMDeviceError` |
| `layer_norm` | `(x: (*, *norm_shape), normalized_shape, weight, bias, eps) -> (*, *norm_shape)` | Normalization across trailing axes | `UVMConfigError`, `UVMShapeError`, `UVMDeviceError` |
| `max_pool2d` | `(x: (N, C, H, W), kernel_size, stride=None, padding=0) -> (N, C, H_out, W_out)` | Explicit $-\infty$ padding (`p <= k // 2`) + `Tensor.unfold` + `.max(dim=-1)` | `UVMConfigError`, `UVMShapeError` |
| `flatten` | `(x: (*), start_dim=1, end_dim=-1) -> (*)` | Contiguous dimension flattening (`ndim >= 1`) | `UVMConfigError`, `UVMShapeError` |
| `log_softmax` | `(logits: (*), dim=-1) -> (*)` | Log-sum-exp stabilized $(z_i - m) - \log \sum_k \exp(z_k - m)$ | `UVMConfigError`, `UVMShapeError`, `UVMNumericalError` |
| `cross_entropy_loss` | `(logits: (N, C), targets: (N,), reduction="mean") -> scalar \| (N,)` | $-\text{log\_softmax}(z)_{y_n}$ reduced over batch | `UVMConfigError`, `UVMShapeError`, `UVMDataValidationError`, `UVMNumericalError` |
| `upsample_nearest2d` | `(x: (N, C, H, W), scale_factor: int \| tuple[int, int]=2) -> (N, C, H*sh, W*sw)` | Pure-tensor nearest-neighbor upsampling via `repeat_interleave` | `UVMConfigError`, `UVMShapeError` |
| `assert_finite` | `(tensor: (*), name="tensor") -> (*)` | Asserts `torch.all(torch.isfinite(tensor))` | `UVMNumericalError` |

**Known Limitations (`uvm.ops`):**
- `conv2d` materializes unfolded `im2col` patches (`(N, groups, H_out * W_out, C_in/g * kH * kW)`), trading higher peak memory for full UVM transparency and pure-tensor implementation.
- `uvm/ops/_validation.py` remains solely as a thin backward-compatible re-export of `uvm.core.validation.parse_pair`.

---

## 3. `uvm.layers` — Stateful Layers & Initialization

- **`uvm/layers/init.py`:** `calculate_fan_in_and_fan_out`, `zeros_`, `ones_`, `uniform_`, `normal_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_` (all execute under `torch.no_grad()` on `UVMParameter` or `torch.Tensor`).
- **`Linear(in_features, out_features, bias=True, device=None, dtype=None)`:** Kaiming uniform weight + uniform fan-in bias.
- **`Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, device=None, dtype=None)`:** Weight shape `(out_channels, in_channels // groups, kH, kW)`; Kaiming uniform weight + uniform fan-in bias.
- **`ReLU()`, `LeakyReLU(negative_slope=0.01)`, `SiLU()`, `GELU()` & `build_activation` (`uvm/layers/activations.py`):** Stateless activation `UVMModule`s wrapping `uvm.ops.activations`.
- **`BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, ...)` & `LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True, bias=True, ...)` (`uvm/layers/normalization.py`):** Normalization modules built on `UVMModule` and `UVMParameter`.
- **`ResidualBlock(in_channels, out_channels, stride=1, ...)` (`uvm/layers/blocks.py`):** Two-conv residual block supporting identity and projection shortcuts, configurable norm/activation, `residual_scale`, and `zero_init_residual`.
- **`ConvBNAct(...)` & `SPPContext(...)` (`uvm/layers/blocks.py`):** Composable `Conv2d -> Norm -> Activation` building block (`bias=None` auto-disables conv bias when normalized) and multi-scale Spatial Pyramid Pooling context block (`1x1` reduction, three sequential `MaxPool2d`, concatenation, `1x1` fusion).
- **`Flatten(start_dim=1, end_dim=-1)` & `UpsampleNearest2d(scale_factor=2)` (`uvm/layers/shape.py`):** Pure-tensor shape ops separated from `MaxPool2d` (`uvm/layers/pooling.py`) and re-exported by `uvm.layers`.
- **`Sequential(*modules)`:** Ordered `UVMModule` container supporting `len()`, iteration, integer indexing, and sequential `forward()`.
- **`CrossEntropyLoss(reduction="mean")`:** `UVMModule` wrapper around `uvm.ops.cross_entropy_loss`.

**Known Limitations (`uvm.layers`):**
- `Conv2d`, `Linear`, `BatchNorm2d`, `LayerNorm`, and `ResidualBlock` default to `device="cpu"` unless `device` is passed explicitly or `.to(device)` is called afterward.
- `norm="layernorm"` in `ResidualBlock` requires fixed `norm_spatial_shape=(H_out, W_out)` (or a custom `norm` callable).
- `BatchNorm2d` requires `N * H * W > 1` in `train()` mode when `track_running_stats=True`.

---

## 4. `uvm.architectures` & `uvm.data`

### `uvm/architectures/mnist_cnn.py` (`UVMMnistCNN`)
- **Purpose:** Custom 28x28 CNN classifier starting from random initialization.
- **Architecture:** `Conv2d(1->C, 3x3, p=1) -> ReLU -> MaxPool2d(2) -> Conv2d(C->2C, 3x3, p=1) -> ReLU -> MaxPool2d(2) -> Flatten -> Linear(2C*7*7->H) -> ReLU -> Linear(H->num_classes)`.
- **Shapes:** `(N, in_channels, 28, 28) -> (N, num_classes)`. Rejects non-28x28 inputs with `UVMShapeError`.
- **Public Methods:** `forward(x)`, `architecture_config() -> dict[str, Any]`.

### `uvm/architectures/backbone.py` & `uvm/architectures/neck.py` (`UVMBackbone`, `UVMPANNeck`)
- **Purpose:** Task-agnostic multi-scale residual CNN backbone (`C2`–`C5` at strides `4/8/16/32`) and bidirectional Top-Down + Bottom-Up Path-Augmented FPN neck (`P3`–`P5` at strides `8/16/32`) built exclusively from UVM primitives.
- **Presets (`BACKBONE_PRESETS`):** `micro`, `nano`, `small` (`3,966,744` backbone / `1,696,000` neck trainable params), and `base`.
- **Public Interfaces:** `UVMBackboneConfig`, `UVMBackbone` (including `out_feature_names`, `out_channels`, `out_strides`, `complexity_report(input_shape)` -> `BackboneComplexityReport`), `BackboneRegistry`, `BACKBONE_REGISTRY`, `build_backbone(...)`, `UVMPANNeckConfig`, `UVMPANNeck`.
- **Error Conditions:** Raises `UVMShapeError` on non-4D inputs, channel mismatches, spatial dims `< min_input_size` or non-divisible by `32`, or non-2x neck feature pyramids; raises `UVMConfigError` on invalid presets/stages/out_indices.

### `uvm/data/mnist.py` & `uvm/data/synthetic.py`
- **Public Interfaces:** Real IDX parsing (`load_idx_images`, `load_idx_labels`, `load_mnist_idx_dataset(dataset_dir)` in `uvm/data/mnist.py`) separated from deterministic offline pattern generation (`make_synthetic_digit_batches(...)` in `uvm/data/synthetic.py`), both re-exported from `uvm.data`.
- **Error Conditions:** Raises `UVMDataValidationError` on missing IDX files, invalid magic numbers (`2051`/`2049`), truncated/corrupt byte lengths, or image/label count mismatches.
- **Known Limitations:** No general ImageFolder/COCO/YOLO loaders or augmentations exist yet (scheduled for **UVM Trainer v0.1**).

---

## 5. `uvm.training` & `uvm.evaluation`

### `uvm/training/optimizers.py` (`Optimizer`, `SGD`, `Adam`, `AdamW`)
- **Public Interfaces:** Backward-compatible `param_groups` (`add_param_group()`, `get_lr()`, `get_lrs()`, `set_lr()`, `set_lrs()`), `zero_grad(set_to_none=True)`, `to(device)`, `step()`, `state_dict()`, `load_state_dict(state_dict)` across `SGD`, `Adam`, and decoupled-decay `AdamW`. `load_state_dict` validates and synchronizes `defaults`, `param_groups`, mirror attributes, and device-matched parameter state tensors.
- **Error Conditions:** `UVMConfigError` on invalid hyperparameters/empty/duplicate params; `UVMNumericalError` on `NaN`/`Inf` gradients; `UVMCheckpointError` on mismatched optimizer type, param count, group structure, tensor shape, non-finite state tensors, invalid state keys, or corrupt `defaults`.

### `uvm/training/schedulers.py`, `clipping.py`, `history.py`, `callbacks.py`
- **Schedulers (`LRScheduler`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`, `WarmupLRScheduler`):** Per-group proportional LR adjustment, epoch- or update-stepped schedules, and unified piecewise warmup -> decay (`"constant"`, `"cosine"`, `"step"`, `"multistep"`, `"exponential"`, `"linear"`) capturing base LRs once without double-init corruption.
- **Gradient Clipping (`clip_grad_norm_`, `clip_grad_value_`):** In-place global norm and elementwise clamping returning `GradNormStats` / `GradValueStats`; raises `UVMNumericalError` before mutating any gradient on `NaN`/`Inf`. *(Note: `clip_grad_value_` performs per-tensor `.item()` syncs.)*
- **`TrainingHistory` & `EpochMetrics`:** Dataset-agnostic `Sequence[EpochMetrics]` supporting nullable `train_accuracy=None` (distinct from valid `0.0`), arbitrary `train_metrics`/`val_metrics`/`custom_metrics`, series gating (`to_dict()`), and atomic JSON persistence. `EpochMetrics.learning_rate` consistently records the group-0 LR active at epoch entry (pre-step).
- **Callbacks (`CallbackList`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateMonitor`, `ProgressLogger`):** `CallbackList.on_epoch_end` dispatches two-phase epoch finalization (`on_epoch_end` across all callbacks followed by `on_epoch_finalize`), ensuring `ModelCheckpoint` snapshots complete post-epoch-end state for every callback regardless of registration order without masking exceptions. `BatchMetrics` supports optional `accuracy=None` and `metrics` dict; `_extract_monitored_metric` routes `"val.<k>"`, `"train.<k>"`, `"custom.<k>"`, and bare keys; `ProgressLogger` renders available metrics when `accuracy` is `None`. *(Note: `on_train_end` is skipped if training aborts via exception.)*

### `uvm/training/trainer.py` (`Trainer`, `train_one_epoch`)
- **Behavior:** Preserves legacy `Trainer(model, CrossEntropyLoss(), optimizer)` while supporting any `TrainableTaskProtocol` (`task=...`), unified gradient accumulation and loss/metric normalization across all four `loss_reduction` modes (`"mean"`, `"sum"`, `"step_mean"`, `"none"`) for both `gradient_accumulation_steps == 1` and `> 1`, once-per-update gradient clipping & batch scheduler stepping, `set_epoch()` hook, `start_global_step`, finite validation, and consistent pre-step `EpochMetrics.learning_rate` telemetry.

### `uvm/evaluation/evaluator.py` (`evaluate_classifier`, `EvaluationResult`)
- **Behavior:** Preserves prior `model.training` flag, switches to `eval()`, runs under `torch.no_grad()`, checks `assert_finite`, and computes weighted loss, overall accuracy, sample count, and `per_class_accuracy`.

### `uvm/training/checkpoint.py`
- **Public Interfaces:** `CHECKPOINT_FORMAT_VERSION = 3`, `SUPPORTED_CHECKPOINT_FORMAT_VERSIONS = (1, 2, 3)`, `compute_config_hash`, `save_checkpoint`, `load_checkpoint(..., callbacks=..., expected_task=..., allow_partial_cuda_rng_restore=False)`, `save_independent_model`.
- **Safety & Portability Guarantees:** Preserves `v1`/`v2` compatibility; `v3` persists `param_groups`, `callbacks_state_dict`, `global_step`, and `training_history` (returning `restored_history`) atomically on CPU (`weights_only=True`) with portable `CPU <-> CUDA` weight/optimizer/scheduler loads and fail-loud CUDA RNG enforcement.
