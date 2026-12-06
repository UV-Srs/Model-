# UVM Core v0.2 — Component & Training Stability Guide

**Milestone:** `UVM Core v0.2` (`v0.2.0`, Verified `main` Commit: `f505324ece3126bbf39e05f06c37e63949219c66`)  
**Status:** CPU & Physical NVIDIA Tesla T4 Validated on `main` (`78 passed, 24 skipped` locally on `Python 3.11.9` / `torch 2.15.0+cpu`; `102 passed`, `24 CUDA passed`, `ruff` & `mypy` clean across 44 files, and `max_abs_diff=0.00e+00` reload on Colab Tesla T4; synthetic benchmark validates framework mechanics rather than real-world generalization)  

---

## 1. PyTorch Backend Boundary

All Core v0.2 modules preserve UVM's strict separation rules:
- **Zero `torch.nn.*` or `torch.optim.*` module/class wrapping:** `BatchNorm2d`, `LayerNorm`, `LeakyReLU`, `SiLU`, `GELU`, `ResidualBlock`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`, `clip_grad_norm_`, and `clip_grad_value_` are implemented directly on `UVMModule`, `UVMParameter`, `uvm.ops.*`, and `Optimizer`.
- **Current Autograd Contract:** Elementary `torch.Tensor` kernels and `torch.autograd` remain the execution/differentiation backend behind `uvm.ops` (no custom `uvm.autograd` engine is claimed yet).

---

## 2. Public APIs, Math & Configuration Options

### A. `BatchNorm2d` (`uvm.layers.normalization` / `uvm.ops.batch_norm2d`)
- **Signature:** `BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)`
- **Math:** Over `(N, C, H, W)`, computes per-channel mean and biased variance across `(N, H, W)` in `train()` mode (`running_var` updated with Bessel-corrected `M / (M - 1)` where `M = N * H * W`), or normalizes using stored running buffers in `eval()` mode (`num_batches_tracked` tracks steps; `momentum=None` uses cumulative average `1 / N_batches`).
- **Known Limitations:** Requires `N * H * W > 1` in `train()` mode when `track_running_stats=True`.

### B. `LayerNorm` (`uvm.layers.normalization` / `uvm.ops.layer_norm`)
- **Signature:** `LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True, bias=True, device=None, dtype=None)`
- **Math:** Reduces mean and biased variance over trailing `normalized_shape` axes (`(*, *normalized_shape)`), normalizing and broadcasting optional affine `weight`/`bias`.

### C. `ResidualBlock` (`uvm.layers.blocks`) & Activations (`uvm.layers.activations`)
- **Signature:** `ResidualBlock(in_channels, out_channels, stride=1, *, kernel_size=3, padding=None, dilation=1, groups=1, norm="batchnorm", norm_spatial_shape=None, activation="relu", bias=None, residual_scale=1.0, zero_init_residual=False, device=None, dtype=None)`
- **Paths:** `Conv2d -> [Norm] -> [Act1] -> Conv2d -> [Norm]`; identity shortcut when `in_channels == out_channels` and `stride == (1, 1)`, else `1x1 Conv2d(stride) -> [Norm]` projection; merges `act2(residual_scale * main + skip)`.
- **Normalization Note:** Using `norm="layernorm"` on 4D tensors requires passing `norm_spatial_shape=(H_out, W_out)` (or a custom `norm` callable `Callable[[int], UVMModule]`).

### D. Learning-Rate Schedulers (`uvm.training.schedulers`)
- **Implementations:** `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR` (all inheriting `LRScheduler`).
- **Stepping Contract:** `Trainer.fit(..., scheduler=..., scheduler_step_on="epoch")` steps once per epoch at epoch end (default), recording the epoch's active LR in `EpochMetrics.learning_rate` before advancing; when `scheduler_step_on="batch"`, `BatchMetrics.learning_rate` records each batch's LR before stepping and `EpochMetrics.learning_rate` records the post-batch final LR of that epoch.
- **Boundary Note:** `CosineAnnealingLR` clamps `progress = min(max(epoch, 0), T_max) / T_max`, avoiding zero-division bugs past `T_max`, and validates `eta_min <= base_lr` before mutating optimizer LR. `state_dict()` / `load_state_dict()` preserve `base_lr`, `last_epoch`, and sync `optimizer.set_lr(...)`.

### E. Gradient Clipping (`uvm.training.clipping`)
- `clip_grad_norm_(parameters, max_norm, norm_type=2.0, *, error_if_nonfinite=True) -> GradNormStats`
- `clip_grad_value_(parameters, clip_value, *, error_if_nonfinite=True) -> GradValueStats`
- Skips frozen / `grad is None` parameters, returns exact clipping statistics, and raises `UVMNumericalError` before modifying any gradient if `NaN`/`Inf` is present.
- **Deferred Technical Debt:** `clip_grad_value_` currently performs per-tensor `.item()` checks rather than a single stacked GPU reduction.

### F. `TrainingHistory` (`uvm.training.history`) & Callbacks (`uvm.training.callbacks`)
- `TrainingHistory`: Implements `Sequence[EpochMetrics]` (`len`, indexing, iteration), tracks losses, accuracies, LR, epoch durations, arbitrary custom scalar metrics, schema-consistency validation, `get_series()`, `best_epoch()`, `to_dict()` (omitting `val_accuracy` series when never recorded), and atomic `save()` / `load()`.
- `CallbackList` & Built-ins (`EarlyStopping`, `ModelCheckpoint`, `LearningRateMonitor`, `ProgressLogger`): Deterministic ordered dispatch over `on_train_{begin,end}`, `on_epoch_{begin,end}`, and `on_batch_{begin,end}`; full `state_dict()` support; unmodified exception propagation (if an exception aborts training, `on_train_end` is skipped intentionally rather than masking the error); zero hidden mutation of model weights or optimizer LR.

### G. Reproducibility & Checkpoints (`uvm.core.reproducibility`, `uvm.training.checkpoint`)
- Added `get_rng_state()`, `set_rng_state(state, *, allow_partial_cuda_restore=False)`, `create_generator()`, `deterministic_shuffle_indices()`, `normalize_experiment_config()`, `compute_experiment_config_hash()`, and `capture_reproducibility_metadata()`.
- `CHECKPOINT_FORMAT_VERSION = 2` (`SUPPORTED_CHECKPOINT_FORMAT_VERSIONS = (1, 2)`) stays backward-compatible with `v0.1.0` checkpoints while storing optional scheduler, history, RNG (`weights_only=True` safe), and experiment config metadata.
- **Portability vs. Exact RNG Continuation:** `load_checkpoint(..., restore_rng=False)` portably transfers model, optimizer, and scheduler state across `CPU <-> CUDA`. Calling `load_checkpoint(..., restore_rng=True)` on a CUDA-saved checkpoint when CUDA is unavailable raises `UVMDeviceError` by default unless `allow_partial_cuda_rng_restore=True` is passed explicitly (which restores Python/NumPy/PyTorch CPU RNGs and reports `rng_restore_status["torch_cuda"] = False`).
- **Explicit Limitation:** Bitwise determinism is **not** guaranteed across different CPU/GPU hardware, CPU vs. CUDA, or PyTorch ops lacking deterministic GPU kernels (`warn_only=True`).

---

## 3. Usage Example

```python
from uvm.layers import CrossEntropyLoss, ResidualBlock
from uvm.training import (
    Adam,
    CosineAnnealingLR,
    EarlyStopping,
    LearningRateMonitor,
    Trainer,
)

block = ResidualBlock(8, 16, stride=2, norm="batchnorm", activation="silu")
```

Run the end-to-end Core v0.2 script locally on CPU:
```powershell
.\.venv\Scripts\python.exe examples/train_core_v0_2.py --device cpu --epochs 6
```

Run physical GPU validation on Google Colab (Tesla T4) on merged `main`, preserving Colab's preinstalled CUDA PyTorch build after checking dev dependencies:
```bash
git fetch origin && git checkout main && git pull --ff-only origin main
pip install -e . --no-deps  # after confirming pytest, ruff, mypy are installed
pytest -m cuda -v
pytest -v
ruff check .
mypy uvm
python examples/train_core_v0_2.py --device cuda --epochs 6
```
