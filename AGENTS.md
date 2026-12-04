# AGENTS.md — Canonical Coding-Agent Entry Point for UVM

This file is the **single canonical instruction entry point** for all AI coding agents (including Antigravity, Claude, and other independent agents) working in `C:\UVM`.

---

## 1. Project Identity & Mission

**UVM (Universal Vision Model)** is a long-term, independently engineered AI model architecture ecosystem. Its initial focus is **Computer Vision** (**UVM Core v0.1** through **UVM Studio v0.1**), with planned expansion to **NLP, Audio, and other modalities** (**UVM Multimodal v0.1**).

Our goal is genuine engineering depth—owning UVM's tensor operations, layers, forward/backward propagation, optimizers, computational graph, training orchestration, serialization, and inference—while keeping every module readable, explicit, testable, and mathematically verifiable.

---

## 2. Official Milestone Sequence & Current State

Always use the official named milestones (never generic numbered phase labels):

| # | Milestone | Target Release | Current Status |
| :-: | :--- | :--- | :--- |
| 1 | **UVM Foundation** | `v0.0.1-plan` | `Completed (Approved)` |
| 2 | **UVM Core v0.1** | `v0.1.0` | `Implemented (Awaiting Owner Review)` |
| 3 | **UVM Core v0.2** | `v0.2.0` | `Not Started` |
| 4 | **UVM Backbone v0.1** | `v0.3.0` | `Not Started` |
| 5 | **UVM Vision v0.1** | `v0.4.0` | `Not Started` |
| 6 | **UVM Geometry v0.1** | `v0.5.0` | `Not Started` |
| 7 | **UVM Trainer v0.1** | `v0.6.0` | `Not Started` |
| 8 | **UVM Deploy v0.1** | `v0.7.0` | `Not Started` |
| 9 | **UVM Studio v0.1** | `v0.8.0` | `Not Started` |
| 10 | **UVM Multimodal v0.1** | `v1.0.0` | `Not Started` |

**Gate Rule:** Never begin implementing the next milestone without explicit project-owner approval.

---

## 3. Repository Structure & Implemented vs. Planned Status

Only describe code as existing when it is actually present in `uvm/`:

- **Implemented (`UVM Core v0.1` — `v0.1.0`):**
  - `uvm/core/`: `UVMParameter`, `UVMModule`, `resolve_device`, `is_cuda_available`, `get_device_info`, `ensure_same_device`, `set_seed`, `generate_model_id`, `parse_pair`, `assert_finite`, `UVMError` hierarchy.
  - `uvm/ops/`: `linear`, `conv2d`, `relu`, `max_pool2d`, `flatten`, `log_softmax`, `cross_entropy_loss` (plus re-exported `assert_finite`).
  - `uvm/layers/`: `init` (`calculate_fan_in_and_fan_out`, `zeros_`, `ones_`, `uniform_`, `normal_`, `xavier_*`, `kaiming_*`), `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `shape.Flatten`, `Sequential`, `CrossEntropyLoss`.
  - `uvm/architectures/`: `UVMMnistCNN`.
  - `uvm/data/`: `mnist` (`load_idx_images`, `load_idx_labels`, `load_mnist_idx_dataset`), `synthetic` (`make_synthetic_digit_batches`).
  - `uvm/training/`: `Optimizer`, `SGD`, `Adam`, `EpochMetrics`, `train_one_epoch`, `Trainer`, `save_checkpoint`, `load_checkpoint`, `save_independent_model`.
  - `uvm/evaluation/`: `EvaluationResult`, `evaluate_classifier`.
  - `examples/train_mnist_cnn.py`, `tests/`.
- **Directory Skeleton Only (Not Yet Implemented):**
  - `uvm/geometry/` (**UVM Geometry v0.1**), `uvm/tasks/` (**UVM Vision v0.1** & **UVM Geometry v0.1**), `uvm/inference/` & `uvm/export/` (**UVM Deploy v0.1**), `uvm/api/` (**UVM Trainer v0.1** & **UVM Deploy v0.1**), `configs/`, `notebooks/`.

---

## 4. Non-Negotiable Architectural Restrictions

1. **Zero Pretrained Models or Weights:** Never import `torchvision.models`, `timm`, `ultralytics`, `segmentation_models_pytorch`, or pretrained weights inside `uvm/`. All models initialize randomly via `uvm.layers.init`.
2. **No `torch.nn` / `torch.optim` Shortcuts:** Never subclass `torch.nn.Module`, `torch.nn.Parameter`, or `torch.optim.Optimizer`, and never instantiate `torch.nn.Linear`, `torch.nn.Conv2d`, `torch.nn.CrossEntropyLoss`, etc. `UVMModule` explicitly rejects assigning `torch.nn.Module` or `torch.nn.Parameter`.
3. **Current Autograd Boundary:** PyTorch tensors and `torch.autograd` are used for initial gradient computation (`v0.1.0`). Do not claim a custom UVM autograd engine exists yet.
4. **Strict DAG Dependencies:** Lower layers must never import higher layers (see [docs/DEPENDENCY_GRAPH.md](docs/DEPENDENCY_GRAPH.md)).
5. **Single Responsibility & Clean Separation:** Never mix architecture definitions with training loops, math ops with model serialization, data loading with inference, or UI with engine internals.
6. **Model Independence:** Every saved model lives in an isolated `trained_models/<model_id>/` bundle; saving one model must never overwrite another.
7. **Fail-Loud Validation:** Raise typed `UVMError` subclasses (`UVMConfigError`, `UVMShapeError`, `UVMDataValidationError`, `UVMDeviceError`, `UVMCheckpointError`, `UVMExportError`, `UVMNumericalError`); never swallow errors silently.
8. **Git Exclusions:** Never commit `.venv/`, `datasets/`, `trained_models/`, `experiments/`, `*.pt`, `*.onnx`, `*.safetensors`, or secrets.

---

## 5. Standard Commands (Isolated `.venv`)

All checks run inside `.venv` (`Python 3.11.9`, `torch 2.15.0+cpu`, `numpy 2.2.6`):

```powershell
# Run complete regression test suite
.\.venv\Scripts\pytest.exe -v

# Run fast unit tests only
.\.venv\Scripts\pytest.exe -m unit -v

# Run float64 finite-difference gradient checks
.\.venv\Scripts\pytest.exe -m grad -v

# Lint and formatting check (PEP 8, imports, bugbear, line length <= 100)
.\.venv\Scripts\ruff.exe check uvm tests examples

# Strict static type check across package
.\.venv\Scripts\mypy.exe uvm

# Run custom CNN benchmark on deterministic synthetic 28x28 digits
.\.venv\Scripts\python.exe examples/train_mnist_cnn.py --synthetic --epochs 6
```

**Verification Honesty Rule:** Never claim a test passed unless you actually executed it after your final edit. Report skipped `@pytest.mark.cuda` tests transparently on CPU-only hosts.

---

## 6. Canonical Documentation Map

- [CLAUDE.md](CLAUDE.md) — Entry pointer for Claude Code / Claude agents.
- [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md) — Subsystem boundaries, implemented vs. planned modules, and deep-engineering evolution plan.
- [docs/MODULE_REFERENCE.md](docs/MODULE_REFERENCE.md) — Detailed API, shape, math, error, and limitation reference for every implemented module.
- [docs/DATA_FLOW.md](docs/DATA_FLOW.md) — End-to-end tensor, gradient, optimizer, evaluation, and checkpoint flows.
- [docs/DEPENDENCY_GRAPH.md](docs/DEPENDENCY_GRAPH.md) — Verified package DAG, internal import rules, and dependency tiers.
- [docs/DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md) — Step-by-step instructions for adding new ops, layers, optimizers, architectures, and tests.
- [docs/DECISION_LOG.md](docs/DECISION_LOG.md) — Architectural Decision Records (ADRs).
- [docs/ENGINE_EVOLUTION_ROADMAP.md](docs/ENGINE_EVOLUTION_ROADMAP.md) — Long-term roadmap for UVM's 8 independent internal engines.
- [docs/CORE_V0_1_VALIDATION_PLAN.md](docs/CORE_V0_1_VALIDATION_PLAN.md) — Outstanding validation plan for real MNIST and physical CUDA hardware.
- [docs/UVM_GPU_FOUNDATION.md](docs/UVM_GPU_FOUNDATION.md) — GPU device infrastructure, observed host hardware, and multi-project isolation model.
- [docs/UVM_GPU_VALIDATION.md](docs/UVM_GPU_VALIDATION.md) — Automated CUDA & CPU/CUDA numerical consistency test matrix.
- [docs/UVM_GPU_TRAINING_GUIDE.md](docs/UVM_GPU_TRAINING_GUIDE.md) — Exact setup and execution commands for Google Colab GPU and Windows NVIDIA hosts.
- [docs/ENGINEERING_STANDARDS.md](docs/ENGINEERING_STANDARDS.md) — Permanent coding, typing, docstring, and change-management rules.
- [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) — Test categories, scientific validation rules, and marker policy.
- [docs/DEVELOPMENT_ROADMAP.md](docs/DEVELOPMENT_ROADMAP.md) — Full 10-milestone roadmap and acceptance criteria.
- [CONTRIBUTING.md](CONTRIBUTING.md) — GitHub branching, commit, PR, and SemVer release conventions.

