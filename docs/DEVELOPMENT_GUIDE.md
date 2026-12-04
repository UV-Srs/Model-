# UVM — Development Guide

This guide explains how developers and AI coding agents safely extend UVM while preserving architectural boundaries, mathematical correctness, and test coverage.

---

## 1. Change Management Workflow (Mandatory)

Before modifying any existing module:
1. **Inspect** the current implementation and its unit/gradient/integration tests.
2. **Identify dependent components** using [DEPENDENCY_GRAPH.md](DEPENDENCY_GRAPH.md).
3. **Understand existing public interfaces** in [MODULE_REFERENCE.md](MODULE_REFERENCE.md).
4. **Assess potential regressions** (shapes, gradients, checkpoints, device portability).
5. **Plan** the change incrementally within the active, approved milestone.
6. **Implement** without rewriting unrelated working components.
7. **Run affected tests**, then run the **complete regression suite**, `ruff`, and `mypy`.
8. **Update documentation** (`MODULE_REFERENCE.md`, `DATA_FLOW.md`, `DECISION_LOG.md`, `CHANGELOG.md`, `AGENTS.md` if structure changes).
9. **Record ADRs** in [DECISION_LOG.md](DECISION_LOG.md) for any significant design choice.

---

## 2. How to Add a New Component

### Adding a Stateless Operation (`uvm/ops/`)
1. Create or extend a focused file under `uvm/ops/` (e.g., `uvm/ops/normalization.py`).
2. Validate input types, floating-point dtypes, ranks, shapes, and devices (`ensure_same_device`) before running math. Raise `UVMConfigError`, `UVMShapeError`, `UVMDeviceError`, or `UVMNumericalError`.
3. Implement math using explicit PyTorch tensor operations (never `torch.nn.*`).
4. Export from `uvm/ops/__init__.py`.
5. Write:
   - Unit & shape error tests in `tests/unit/`.
   - Independent mathematical reference comparison tests.
   - `float64` `torch.autograd.gradcheck` tests in `tests/gradients/`.

### Adding a Stateful Layer (`uvm/layers/`)
1. Subclass `UVMModule` (never `torch.nn.Module`).
2. Store trainable weights in `UVMParameter` and non-trainable statistics in `self.register_buffer(...)`.
3. Delegate mathematical forward computation to `uvm.ops.*`.
4. Respect `self.training` mode where behavior differs between `train()` and `eval()`.
5. Export from `uvm/layers/__init__.py` and add forward, shape, mode, device, `state_dict`, and `gradcheck` tests.

### Adding an Optimizer (`uvm/training/`)
1. Subclass `uvm.training.optimizers.Optimizer` (never `torch.optim.Optimizer`).
2. Validate hyperparameters eagerly (`UVMConfigError`).
3. Check `torch.isfinite(grad)` (`UVMNumericalError`) and perform parameter updates inside `with torch.no_grad():`.
4. Store per-parameter state keyed by parameter index (`0..N-1`) so `state_dict()` / `load_state_dict()` remain deterministic and checkpoint-safe.
5. Write analytical closed-form multi-step tests in `tests/unit/test_optimizers.py`.

### Adding an Architecture (`uvm/architectures/`)
1. Compose only from `uvm.layers.*` and `UVMModule` (zero pretrained architectures/weights).
2. Implement `.architecture_config() -> dict[str, Any]` so checkpoints validate `architecture_hash` automatically.
3. Validate input tensor rank, channels, and spatial invariants in `forward()` (`UVMShapeError`).
4. Never embed training loops, dataset loading, or checkpoint logic inside architecture classes.
5. Add shape, convergence, checkpoint equivalence, and device portability tests.

---

## 3. Running Verification Checks

Always execute checks using the project's isolated `.venv`:

```powershell
# Complete regression suite
.\.venv\Scripts\pytest.exe -v

# Specific test subsets by marker
.\.venv\Scripts\pytest.exe -m unit -v
.\.venv\Scripts\pytest.exe -m grad -v
.\.venv\Scripts\pytest.exe -m integration -v
.\.venv\Scripts\pytest.exe -m convergence -v

# Static analysis & formatting
.\.venv\Scripts\ruff.exe check uvm tests examples
.\.venv\Scripts\mypy.exe uvm
```

---

## 4. Senior-Engineer & AI-Agent Review Checklist

Before marking any milestone complete, verify every question:
- Can an independent engineer or AI agent understand the module without asking the original author?
- Are responsibilities cleanly separated with zero circular imports?
- Are tensor shapes, public APIs, dependencies, math behavior, errors, configs, and limitations documented?
- Is the implementation verified mathematically (`gradcheck`, analytical references, `NaN`/`Inf` guards)?
- Are tests deterministic, unweakened, and actually executed after the final edit?
- Does documentation match only code that genuinely exists?
