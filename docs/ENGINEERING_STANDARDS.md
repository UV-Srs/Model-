# UVM — Engineering Standards

**Document Status:** Permanent Engineering Excellence Standard (`Active`)

---

## 1. Python Style & Static Typing

- **PEP 8 Compliance:** Strictly follow PEP 8 across all packages, tests, and scripts.
- **Line Length:** Maximum 100 characters per line.
- **Imports:**
  - Use `from __future__ import annotations` in all package modules.
  - Group imports in order: standard library, third-party (`torch`, `numpy`, etc.), local `uvm.*` imports, separated by blank lines.
  - No wildcard imports (`from x import *`).
  - Enforce strict DAG package boundaries (`uvm.core` never imports `uvm.layers`; `uvm.layers` never imports `uvm.training`, etc.).
- **Type Annotations:**
  - Every public function, method, class attribute, and return type must have explicit type annotations.
  - Prefer `collections.abc` (`Iterator`, `Mapping`, `Sequence`, `Callable`) and `pathlib.Path` over legacy `typing` aliases where appropriate in Python 3.11+.
- **Docstrings & Module Contracts:**
  - Write concise, informative Google-style docstrings for every public module, class, and function.
  - Every important module (either in its module docstring or its synchronized entry in [MODULE_REFERENCE.md](MODULE_REFERENCE.md)) must document: (1) Purpose, (2) Responsibilities, (3) Inputs and outputs, (4) Tensor shapes where applicable, (5) Public interfaces, (6) Dependencies, (7) Mathematical behavior where applicable, (8) Error conditions, (9) Supported configurations, and (10) Known limitations.
  - Tensor-processing functions and layers must document expected input/output shapes (e.g., `(N, C_in, H, W) -> (N, C_out, H_out, W_out)`), `Args`, `Returns`, and `Raises`.
  - Comments should explain *why* a non-obvious decision exists, not repeat what the code does.
  - Preserve existing comments and docstrings unrelated to a scoped change.

---

## 2. Architecture & Code Quality Rules

- **No Pretrained Components:** Never import or instantiate `torch.nn.Module` subclasses (`torch.nn.Linear`, `torch.nn.Conv2d`, etc.), `torch.optim.*`, `torchvision.models`, `timm`, `ultralytics`, or downloaded weights inside UVM's engine, layers, architectures, losses, or optimizers.
- **No Duplication:** Extract shared mathematical helpers, parameter validation, or tensor-shape assertions rather than copy-pasting logic across modules.
- **Single Responsibility & Subsystem Separation:** Keep functions and classes cohesive with shallow nesting and early-return validation guards. Never mix architecture definitions with training logic, mathematical operations with model management, data processing with model inference, configuration with implementation details, or UI concerns with neural engine internals.
- **Clarity Over Cleverness:** Avoid unnecessarily clever tricks, meaningless abstractions, excessive indirection, or deliberately unreadable code. Every abstraction must deliver a real technical capability.
- **Architectural Decision Records:** Record significant design choices in [DECISION_LOG.md](DECISION_LOG.md) with Context, Problem, Considered Alternatives, Selected Approach, Reason, Consequences, and Known Trade-offs.
- **No Placeholders or Fake Features:** Never ship stubbed functions, hardcoded fake metrics, or silent no-ops while marking a feature complete.
- **No Hardcoded Paths:** Never hardcode machine-specific paths (e.g., `C:\Users\...` or `/home/...`). Use `pathlib.Path` relative to configurable workspace/project roots or explicit arguments.

---

## 3. Validation, Error Handling & Numerical Safety

### 3.1 Custom Exception Hierarchy (`uvm.core.exceptions`)
All UVM errors inherit from `UVMError`:
- `UVMConfigError`: Invalid hyperparameters, mismatched config schemas, unsupported options.
- `UVMShapeError`: Invalid tensor rank, channel mismatch, negative/invalid spatial output dimensions.
- `UVMDataValidationError`: Corrupt images, invalid bounding boxes/masks/keypoints, missing labels, class index out of range.
- `UVMDeviceError`: Incompatible devices across tensors/parameters or unavailable requested accelerator.
- `UVMCheckpointError`: Missing/corrupt checkpoint, incompatible schema version, mismatched `architecture_config`.
- `UVMExportError`: ONNX export failure or native-vs-ONNX numerical parity mismatch.
- `UVMNumericalError`: NaN/Inf detected during loss, gradient, or parameter update checks.

### 3.2 Fail-Loud Policy
- Never swallow exceptions with bare `except:` or silent `except Exception: pass`.
- Never silently drop or repair invalid annotations during dataset validation; raise `UVMDataValidationError` with file/sample context.
- Validate constructor arguments eagerly (`in_features > 0`, `kernel_size >= 1`, `lr >= 0`, `eps > 0`, etc.).

### 3.3 Numerical Stability Rules
- Guard all divisions and square roots with explicit epsilon (`eps`) validation.
- Use numerically stable formulations (e.g., log-sum-exp in `log_softmax` and `cross_entropy_loss`).
- Assert finite values (`torch.isfinite`) in training/evaluation diagnostics and numerical tests to catch `NaN`/`Inf` immediately.

---

## 4. Device Management & Reproducibility

- **CPU & CUDA Portability:**
  - Never assume CUDA is available.
  - Centralize device resolution in `uvm.core.device.resolve_device(device: str | torch.device | None = None)`.
  - If `"cuda"` is explicitly requested when CUDA is unavailable, raise `UVMDeviceError` loudly rather than silently falling back; if `"auto"` or `None` is requested, select CUDA if available else CPU and log/record the resolved device.
- **Reproducibility:**
  - Every experiment, training run, and test must support explicit random seed control (`set_seed(seed, deterministic=...)`), isolated generators (`create_generator`), deterministic epoch shuffling (`deterministic_shuffle_indices`), and RNG snapshot capture (`get_rng_state`/`set_rng_state`).
  - Record Python version, PyTorch version, device type, resolved seed, deterministic flags, config hash, and explicit reproducibility limitations via `capture_reproducibility_metadata(...)` in `training_metadata.json`.
- **Schedulers, Gradient Clipping & Callbacks (`UVM Core v0.2`):**
  - Scheduler stepping boundaries must be documented and explicit: `Trainer.fit()` steps `LRScheduler` once per epoch by default (`scheduler_step_on="epoch"`), or per batch update when `scheduler_step_on="batch"`.
  - Gradient clipping validates finite thresholds and fails loudly (`UVMNumericalError`) on non-finite gradients by default (`error_if_nonfinite=True`) before mutating gradients.
  - Callbacks run in strict list order, never swallow exceptions, and must never silently modify model weights or optimizer learning rates.

---

## 5. Model Independence & Serialization Rules

- Every trained model writes to its own unique `trained_models/<model_id>/` directory.
- Training runs must never overwrite another model's directory, weights, or metadata.
- All file writes for checkpoints and metadata JSON must be atomic (write to a temporary file in the target directory, flush, then `os.replace`).

---

## 6. Change Management & Milestone Reporting Protocol

Before modifying code in any milestone:
1. Inspect `git status` (once initialized) and existing files in scope.
2. Explain the intended changes and list files to create or modify.
3. Identify risks and dependencies.
4. Implement scoped changes only for the active milestone.
5. Run targeted tests, full regression suite, formatting, and static checks.
6. Fix all defects without weakening tests or hiding failures.
7. Update relevant documentation (including `CHANGELOG.md` and milestone status).
8. Present a final milestone report covering: implemented scope, files created/modified, dependency changes, exact commands and tests executed, actual observed results, known limitations, remaining work, and acceptance criteria status.
