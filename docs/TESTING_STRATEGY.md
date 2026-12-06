# UVM — Testing & Scientific Validation Strategy

**Document Status:** Updated for `UVM Core v0.2` (`v0.2.0` Validated on `main` at `f505324`)

---

## 1. Non-Negotiable Testing Policy

1. Write or update tests alongside every feature or bug fix.
2. Run targeted tests for the modified module(s).
3. Run the **complete regression suite** (`pytest`) before declaring any change complete.
4. Fix all failures caused by changes and rerun tests.
5. Run formatting and static analysis checks (`ruff`, `mypy`, or configured equivalents).
6. Explicitly record any untested behavior, skipped device path, or environment limitation.
7. **Zero Dishonesty Rule:**
   - Never report a test as passed unless it actually ran after the final edit.
   - Never weaken assertions merely to make failing tests pass.
   - Never delete failing tests to hide defects.

---

## 2. Test Taxonomy & Coverage Matrix

Every milestone enforces tests across the following 9 categories:

| Category | Purpose | Verification Method |
| :--- | :--- | :--- |
| **1. Unit Tests** | Validate isolated components (`UVMModule`, `UVMParameter`, `init`, layers, losses, optimizers, geometry math) | Deterministic inputs, edge cases, invalid-arg error raising |
| **2. Integration Tests** | Verify end-to-end flows (`dataset -> model -> train -> eval -> save -> load -> predict -> export`) | Temporary workspace fixtures (`tmp_path`), artifact schema checks |
| **3. Shape Tests** | Guarantee tensor rank, channel, stride, padding, and spatial dimension contracts | Valid shapes + negative/invalid shape assertions raising `UVMShapeError` |
| **4. Gradient Tests** | Prove mathematical correctness of backward pass through `uvm.ops` and `uvm.layers` | `torch.autograd.gradcheck` (in `float64`) comparing analytical vs. finite-difference gradients |
| **5. Numerical Tests** | Verify exact math and numerical stability | Hand-computed analytical formulas (e.g., cross-entropy log-sum-exp, SGD momentum, Adam $\hat{m}_t/\hat{v}_t$), extreme logits (`1e4`, `-1e4`), `torch.isfinite` checks |
| **6. Training Convergence Tests** | Confirm learning dynamics work end-to-end | Overfitting tiny fixed batches to near-zero loss + held-out accuracy improvement on synthetic/MNIST tasks |
| **7. Checkpoint Tests** | Guarantee model independence and bit/tolerance-exact reproducibility | Save/load round-trip asserting `torch.allclose(..., atol=0, rtol=0)` on CPU predictions, optimizer state resumption, and unique `model_id` isolation |
| **8. Device Tests** | Verify CPU portability and CUDA execution where hardware exists | Parameterized `cpu` (always runs) and `cuda` (runs when `torch.cuda.is_available()`, explicitly marked skipped otherwise—never faked) |
| **9. Regression Tests** | Protect existing invariants across milestones | Full `tests/` execution + ONNX Runtime numerical parity checks (`UVM Deploy v0.1`+) |

---

## 3. Suite Structure & Execution Conventions

```text
tests/
├── conftest.py                 # Shared deterministic seeds, temp model dirs, device fixtures
├── unit/
│   ├── test_core_module.py
│   ├── test_ops_math.py
│   ├── test_layers.py
│   ├── test_losses.py
│   └── test_optimizers.py
├── gradients/
│   └── test_gradcheck.py       # float64 finite-difference verification
├── integration/
│   ├── test_training_pipeline.py
│   └── test_checkpoint_independence.py
├── convergence/
│   └── test_mnist_and_synthetic.py
└── device/
    └── test_device_portability.py
```

### Pytest Markers
- `@pytest.mark.unit`: Fast deterministic unit, shape, and numerical tests (target runtime: seconds).
- `@pytest.mark.grad`: `float64` finite-difference gradient checks.
- `@pytest.mark.integration`: Multi-module pipeline, checkpoint, and export tests.
- `@pytest.mark.convergence`: Controlled training convergence tests (synthetic and MNIST).
- `@pytest.mark.cuda`: Requires CUDA hardware; skipped transparently with reason `"CUDA device unavailable"` on CPU-only hosts.
- `@pytest.mark.slow`: Longer benchmarks (e.g., full-epoch MNIST convergence), run on milestone gates.

---

## 4. UVM Core v0.1 Specific Verification Plan

To pass **UVM Core v0.1** acceptance criteria, the test suite must verify:
1. **Forward & Shape:** `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Sequential`, `UVMMnistCNN` on valid and malformed inputs (asserting `UVMShapeError` on bad ranks/channels/spatial dimensions).
2. **Linear Mathematical Verification:** Compare `Linear(x)` (with `bias=True` and `bias=False`) against explicit analytical matrix multiplication $x W^\top + b$.
3. **Conv2D Independent Reference Comparison:** Compare UVM `Conv2d` outputs against an independent naive loop / `im2col`-matmul reference across varying kernel sizes, strides, paddings, dilations, groups, and bias settings.
4. **Gradient Verification (Finite Differences):** Run `torch.autograd.gradcheck` in `float64` (central finite differences) on `uvm.ops.linear`, `uvm.ops.conv2d`, `uvm.ops.relu`, `uvm.ops.max_pool2d`, `uvm.ops.flatten`, `uvm.ops.cross_entropy_loss`, and composed layers.
5. **Optimizer Math:**
   - `SGD` (vanilla, momentum, weight decay) step-by-step equality against analytical closed-form equations.
   - `Adam` ($\beta_1, \beta_2, \epsilon$, bias correction) step-by-step equality across multiple steps against analytical formulas.
6. **NaN & Infinity Detection:** Extreme inputs/logits (`[-1e4, 1e4]`) produce finite losses and finite gradients (`torch.isfinite`), and injected `NaN`/`Inf` values trigger `UVMNumericalError` rather than silently propagating.
7. **Convergence:**
   - Controlled synthetic dataset learning tests and `UVMMnistCNN` demonstrate clear loss reduction and held-out validation accuracy above chance.
8. **Checkpoint Equivalence & Model Independence:**
   - Saving model A and model B creates distinct `model_id` folders without overwriting.
   - Loading model A into a fresh instance reproduces identical outputs (`atol=0, rtol=0` on CPU) to pre-save `eval()` outputs and rejects incompatible architecture configs with `UVMCheckpointError`.
9. **Device Execution Tests:**
   - 100% pass rate on CPU (`cpu`).
   - Parameterized CUDA execution tests (`cuda`) pass when compatible CUDA hardware is available and skip transparently with `"CUDA device unavailable"` otherwise.

### 4.1 UVM Core v0.2 Specific Verification Plan
To pass **UVM Core v0.2** acceptance criteria, the test suite verifies:
1. **`BatchNorm2d` & `LayerNorm`:** Analytical mean/variance agreement, `train()` vs. `eval()` running statistics updates and freezing, affine vs. non-affine modes, CMA momentum, multi-shape broadcasting, `float64` finite-difference gradchecks, and CPU/CUDA parity.
2. **`ResidualBlock` & Activations (`LeakyReLU`, `SiLU`, `GELU`):** Identity vs. strided/channel projection shortcuts, `BatchNorm2d` and `LayerNorm` integration, multi-block backward propagation, `UVMShapeError` validation, and `float64` finite-difference gradchecks.
3. **LR Schedulers (`StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`):** Closed-form LR schedules, boundary clamping, invalid config rejection (`UVMConfigError`), state serialization, and mid-training resume equivalence.
4. **Gradient Clipping (`clip_grad_norm_`, `clip_grad_value_`):** Hand-computed $L_1$/$L_2$/$L_\infty$ norm and elementwise clamping statistics, missing/zero gradient handling, non-finite fail-loud protection (`UVMNumericalError`), and CUDA execution.
5. **`TrainingHistory`, Callbacks & Reproducibility:** Schema consistency checks, JSON persistence, deterministic hook ordering, exception propagation, `EarlyStopping` + `ModelCheckpoint` + `LearningRateMonitor` + `ProgressLogger`, `weights_only=True` RNG state round-trip, and mid-run checkpoint resume equivalence across `v1`/`v2` formats.

---

## 5. Scientific Validation Standards

- Never report **training accuracy alone** as evidence of model quality.
- Every model evaluation must compute metrics on a **held-out test split** (separate from training and validation splits).
- Report:
  - Task-appropriate primary & secondary metrics (e.g., accuracy + macro-F1 + per-class breakdown for classification; mAP@IoU for detection; mIoU for segmentation; MAE/RMSE for counting/measurement).
  - Train vs. validation/test gap to detect overfitting.
  - Exact random seed, dataset split sizes, architecture config, and optimizer hyperparameters.
- Never fabricate, extrapolate, or estimate benchmark numbers; only report directly measured outputs.
