# Changelog

All notable changes to the UVM (Universal Vision Model) ecosystem will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html) for software releases. Development milestones track project goals independently of shipped release versions.

---

## [Unreleased]

### Changed
- **Core v0.1 Release-Readiness Cleanups (`uvm/core1`):**
  - Moved `parse_pair` and `assert_finite` into `uvm/core/validation.py` (preserving backward-compatible re-exports in `uvm.ops`) to eliminate cross-boundary private imports.
  - Promoted `calculate_fan_in_and_fan_out` to a public function in `uvm/layers/init.py`.
  - Separated `Flatten` (`uvm/layers/shape.py`) from `MaxPool2d` (`uvm/layers/pooling.py`), and real MNIST IDX parsing (`uvm/data/mnist.py`) from synthetic pattern generation (`uvm/data/synthetic.py`).
  - Simplified `UVMModule.load_state_dict` buffer restoration to iterate `buffer_map` directly and updated `set_seed(..., deterministic=None)` so global deterministic algorithm state is preserved unless explicitly specified.
  - Enriched module-level docstrings across `uvm/` and added regression tests in `tests/unit/test_core_v0_1_cleanups.py`.
- **Documentation & Validation (`uvm/core1`):**
  - Added `AGENTS.md`, `CLAUDE.md`, `docs/ARCHITECTURE_MAP.md`, `docs/MODULE_REFERENCE.md`, `docs/DATA_FLOW.md`, `docs/DEPENDENCY_GRAPH.md`, `docs/DEVELOPMENT_GUIDE.md`, `docs/DECISION_LOG.md`, `docs/ENGINE_EVOLUTION_ROADMAP.md`, and `docs/CORE_V0_1_VALIDATION_PLAN.md`.
  - Validated `UVMMnistCNN` on the real MNIST IDX dataset (`54,000` train / `6,000` val / `10,000` held-out test) on CPU, achieving `98.73%` held-out test accuracy (`0.0418` loss) in `141.71s`.

---

## [0.1.0] - 2026-12-03 — Milestone: UVM Core v0.1

### Added
- **Core Engine (`uvm.core`):** Implemented `UVMParameter`, `UVMModule`, device resolution (`resolve_device`, `is_cuda_available`, `get_device_info`, `ensure_same_device`), deterministic seeding (`set_seed`), unique `generate_model_id()`, and custom `UVMError` exception hierarchy.
- **Stateless Ops (`uvm.ops`):** Implemented `linear`, `conv2d` (im2col + matmul with stride, padding, dilation, groups), `relu`, `max_pool2d`, `flatten`, `log_softmax`, `cross_entropy_loss`, and `assert_finite`.
- **Layers & Initialization (`uvm.layers`):** Implemented `init` (`zeros_`, `ones_`, `uniform_`, `normal_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`), `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Sequential`, and `CrossEntropyLoss`.
- **Optimizers, Training & Checkpointing (`uvm.training` & `uvm.evaluation`):** Implemented custom `SGD` (with momentum, dampening, weight decay, Nesterov) and `Adam` (bias-corrected first/second moments), `Trainer`, `evaluate_classifier`, atomic `save_checkpoint` / `load_checkpoint` with architecture-hash validation, and `save_independent_model` isolated bundles.
- **Custom Architecture & MNIST Runner (`uvm.architectures`, `uvm.data`, `examples`):** Implemented `UVMMnistCNN`, IDX3/IDX1 binary MNIST parser, deterministic synthetic 28x28 digit benchmark, and `examples/train_mnist_cnn.py`.
- **Verification Suite (`tests`):** Added unit, shape, analytical reference (`Linear`, `Conv2d`, `MaxPool2d`, `SGD`, `Adam`, `CrossEntropyLoss`), `float64` finite-difference gradient checks, `NaN`/`Inf` detection, convergence, checkpoint equivalence, and CPU/CUDA portability tests.

---

## [0.0.1-plan] - 2026-12-03 — Milestone: UVM Foundation

### Added
- Initialized repository directory structure across `uvm/`, `configs/`, `datasets/`, `experiments/`, `trained_models/`, `notebooks/`, `tests/`, `examples/`, and `docs/`.
- Authored [docs/UVM_ARCHITECTURE.md](docs/UVM_ARCHITECTURE.md), [docs/DEVELOPMENT_ROADMAP.md](docs/DEVELOPMENT_ROADMAP.md), [docs/ENGINEERING_STANDARDS.md](docs/ENGINEERING_STANDARDS.md), [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md), [docs/DEPENDENCY_PLAN.md](docs/DEPENDENCY_PLAN.md), and [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md).
- Added [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [CHANGELOG.md](CHANGELOG.md).
