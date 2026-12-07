# UVM — Module Reference (`UVM Core Training Infrastructure Extensions`)

This document describes **only implemented modules** currently present on `core-training` (`UVM Core v0.1`, `UVM GPU Foundation`, `UVM Core v0.2`, `UVM Backbone v0.1`, and `UVM Core Training Infrastructure Extensions`). All neural engine operations execute on PyTorch tensors and `torch.autograd` (no custom UVM tensor engine or custom autograd engine exists yet).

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
  - `LOSS_REDUCTION_MODES` (`("mean", "sum", "step_mean", "none")`), `TaskStepResult(loss, batch_size, primary_metric=None, metrics=..., loss_reduction="mean")`, `TaskEvalResult(loss, primary_metric_name, primary_metric_value, metrics=..., details=None)`, `TrainableTaskProtocol` (`task_name`, `move_batch_to_device`, `train_step`, `evaluate`).
  - `DeterministicEpochSampler(num_samples, *, shuffle=True, seed=0, epoch=0, drop_last=False)`, `collate_batch(samples)`, `DeterministicBatchLoader(...)`.
- **Behavior & Contracts:** `TaskStepResult` requires a finite scalar tensor (`numel() == 1`). `loss_reduction` specifies micro-batch reduction semantics (`"mean"` sample-mean weighted by $n_j$ and normalized by window samples $N_W$; `"sum"` sample-sum normalized by $N_W$ into sample-mean; `"step_mean"` averaged equally across active steps $k_W$; `"none"` unscaled scalar sum across steps in window). `DeterministicEpochSampler` derives permutations solely from `(seed, epoch)` via isolated generators and validates matching `num_samples`, `shuffle`, `seed`, `drop_last`, and `epoch` in `load_state_dict()`.
- **Error Conditions:** Raises `UVMConfigError` / `UVMNumericalError` on invalid or non-finite task step/eval results or missing explicit shuffle seed, and `UVMCheckpointError` on sampler `state_dict` mismatches.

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
- **Purpose:** Parameter-group optimization built independently of `torch.optim.Optimizer`.
- **Algorithms & Interfaces:**
  - `SGD(params, lr=0.01, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False)`: per-group L2 weight decay, classical/dampened momentum, and Nesterov momentum.
  - `Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`: bias-corrected adaptive moments with coupled L2 weight decay via shared `_BaseAdamOptimizer`.
  - `AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)`: decoupled weight decay ($\theta \leftarrow \theta(1 - \eta\lambda)$ before moment updates) via `_BaseAdamOptimizer`.
  - Parameter-group & state API: `param_groups`, `add_param_group()`, `get_lr(group_index=0)`, `get_lrs()`, `set_lr(lr)` (uniformly updates `defaults["lr"]`, all groups, and `self.lr`), `set_lrs(lrs)` (updates per-group `"lr"` without overwriting `defaults["lr"]`, keeping `add_param_group()` defaults intact across scheduler steps), `zero_grad(set_to_none=True)`, `to(device)`, `step()`, `state_dict()`, and `load_state_dict()`.
- **State Restoration & Error Conditions:** `load_state_dict()` validates `optimizer_type`, `param_count`, `defaults`, `param_groups`, finite state tensors, non-negative integer `"step"` counters, and integer/integer-string state keys (`UVMCheckpointError`), synchronizes `defaults` and subclass mirror attributes cleanly, and moves restored state tensors onto `param.device` and `param.dtype`. Raises `UVMConfigError` on invalid hyperparameters/empty/duplicate params, `UVMNumericalError` on `NaN`/`Inf` gradients, and `UVMDeviceError` on tensor/state device mismatches or CUDA OOM.

### `uvm/training/schedulers.py` (`LRScheduler`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`, `WarmupLRScheduler`)
- **Public Interfaces & Behavior:** Per-group proportional LR scaling (`base_lrs`, `base_lr`, `compute_lrs()`, `get_last_lr()`, `get_last_lrs()`), epoch- or update-stepped schedules (`scheduler_step_on` in `{"epoch", "batch"}`), and unified piecewise `WarmupLRScheduler` (linear warmup followed by `"constant"`, `"cosine"`, `"step"`, `"multistep"`, `"exponential"`, or `"linear"`) computed analytically from untouched `base_lrs`.
- **State Validation & Error Conditions:** Raises `UVMConfigError` on invalid scheduler arguments/pre-mutation `base_lr` checks (`eta_min > peak_lr` validated across every group before mutating optimizer LRs). `load_state_dict()` validates `scheduler_type`, non-negative `last_epoch`, required `config` `Mapping` (exact keys and type-strict values rejecting `bool`-as-`int` and `NaN`), group counts, `base_lr`/`base_lrs`, and `last_lr`/`last_lrs` consistency against computed LRs (`UVMCheckpointError`), while remaining backward-compatible with `v0.2` single-group state dicts omitting `base_lrs`/`last_lrs`.

### `uvm/training/clipping.py`, `history.py`, `callbacks.py`
- **Gradient Clipping (`clip_grad_norm_`, `clip_grad_value_`):** In-place global norm and elementwise clamping returning `GradNormStats` / `GradValueStats`; raises `UVMNumericalError` before mutating any gradient on `NaN`/`Inf`. *(Known Limitation: `clip_grad_value_` performs per-tensor `.item()` syncs.)*
- **`TrainingHistory` & `EpochMetrics`:** Dataset-agnostic `Sequence[EpochMetrics]` supporting nullable `train_accuracy=None` (distinct from valid `0.0`), arbitrary `train_metrics`/`val_metrics`/`custom_metrics`, series gating (`to_dict()`), atomic JSON `save()`/`load()`, and `from_dict()` preserving missing (`None`), valid `0.0`, and nonzero accuracy across legacy and `v3` formats. `EpochMetrics.learning_rate` consistently records the group-0 LR active at epoch entry (pre-step).
- **Callbacks (`CallbackList`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateMonitor`, `ProgressLogger`):** `CallbackList.on_epoch_end` dispatches two-phase epoch finalization (`on_epoch_end` across all callbacks followed by `on_epoch_finalize`) so `ModelCheckpoint` snapshots complete post-epoch-end state for every callback regardless of registration order without masking exceptions (`_pending_save` is cleared cleanly on exception; write errors roll back `best_score`/`best_epoch`/`last_saved_path`; `ModelCheckpoint.load_state_dict` validates matching `monitor`/`mode`). `BatchMetrics` supports optional `accuracy=None` and `metrics` dict; `_extract_monitored_metric` routes `"val.<k>"`, `"train.<k>"`, `"custom.<k>"`, and bare keys; `ProgressLogger` renders available metrics when `accuracy` is `None`. *(Known Limitation: `on_train_end` is skipped if training aborts via an exception.)*

### `uvm/training/trainer.py` (`Trainer`, `train_one_epoch`)
- **Behavior:** Preserves legacy `Trainer(model, CrossEntropyLoss(), optimizer)` and `train_one_epoch(...)` while supporting any `TrainableTaskProtocol` (`task=...`), unified gradient accumulation and loss/metric normalization across all four `loss_reduction` modes (`"mean"`, `"sum"`, `"step_mean"`, `"none"`) for both `gradient_accumulation_steps == 1` and `> 1`, unequal micro-batches, and incomplete final windows; applies gradient clipping and batch scheduler stepping once per update window, invokes `set_epoch()` on epoch-aware loaders, tracks `start_global_step`, enforces finite checks, and records consistent pre-step `EpochMetrics.learning_rate` telemetry.

### `uvm/evaluation/evaluator.py` (`evaluate_classifier`, `EvaluationResult`)
- **Behavior:** Preserves prior `model.training` flag, switches to `eval()`, runs under `torch.no_grad()`, checks `assert_finite`, and computes weighted loss, overall accuracy, sample count, and `per_class_accuracy`.

### `uvm/training/checkpoint.py`
- **Public Interfaces:** `CHECKPOINT_FORMAT_VERSION = 3`, `SUPPORTED_CHECKPOINT_FORMAT_VERSIONS = (1, 2, 3)`, `compute_config_hash`, `save_checkpoint`, `load_checkpoint(..., callbacks=..., expected_task=..., allow_partial_cuda_rng_restore=False)`, `save_independent_model`.
- **Format Versioning, Portability & Error Conditions:** Writes detached CPU tensors atomically via temp file + `os.replace` (`weights_only=True` compatible); `v3` adds `param_groups`, `callbacks_state_dict`, `global_step`, and `training_history` (restored into `payload["restored_history"]`). `load_checkpoint` preserves `v1`/`v2` compatibility (falling back when `param_groups`, `base_lrs`, or `global_step` are absent, and raising `UVMCheckpointError` if `callbacks=` restore is requested on a `v1`/`v2` checkpoint lacking `callbacks_state_dict`), validates task and `architecture_hash`, handles portable `CPU <-> CUDA` model/optimizer/scheduler loads, and raises `UVMDeviceError` on CUDA RNG mismatches unless `allow_partial_cuda_rng_restore=True`. `save_independent_model` refuses `model_id` collisions (`UVMCheckpointError`) and writes `model.pt` (`callbacks=None`, `global_step=None`).
