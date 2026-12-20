# UVM — Universal Vision Model

An independently engineered, modular AI model architecture ecosystem designed from first principles—starting with computer vision and engineered to expand into NLP, audio, and additional modalities.

> **Current Status:** **UVM Core v0.1–v0.2**, **GPU Foundation**, **Backbone v0.1**, **Core Training**, **IMI**, **Vision v0.1–v0.2** (Classification & FCOS Detection), **Geometry v0.1**, **Trainer v0.1**, and **Deploy v0.1** (PR #15, `cf6f69b`) are merged on `main`. Verified on local CPU (`438 passed, 136 skipped, 0 failed`: 134 CUDA-unavailable skips + 2 Windows symlink-privilege skips; `ruff` & strict `mypy` clean across 119 source files). Physical CUDA validation was completed on `Core v0.2` (Google Colab Tesla T4) and remains pending for post-Core-v0.2 milestones. **UVM Studio v0.1** (`v0.8.0`) has `Not Started`.

---

## Core Architectural Principles

- **Custom Neural Architectures Only:** No pretrained backbones, no downloaded weights, and no `torch.nn.*` / `torch.optim.*` shortcuts. Every layer, loss, optimizer, and architecture starts from random initialization.
- **Transparent Engine Boundary:** UVM implements its own `UVMModule`, `UVMParameter`, initialization, layers, forward propagation, losses, optimizers, training loops, evaluation, and export, using PyTorch `torch.Tensor` hardware kernels and `torch.autograd` initially behind a clean `uvm.ops` seam.
- **Independent Model Artifacts:** Every trained model lives in an isolated `trained_models/<model_id>/` bundle with its own configs, weights, labels, preprocessing settings, metrics, and export artifacts.

---

## Official Development Milestones

Milestone names describe development goals; released software uses semantic versioning (`v0.1.0`, `v0.2.0`, `v1.0.0`).

| # | Milestone | Target Release | Status |
| :-: | :--- | :--- | :--- |
| 1 | **UVM Foundation** | Pre-release baseline | `Completed (Approved)` |
| 2 | **UVM Core v0.1** | `v0.1.0` | `Merged on main` |
| 3 | **UVM Core v0.2** | `v0.2.0` | `Merged & Validated on main` |
| 4 | **UVM Backbone v0.1** | `v0.3.0` | `Merged on main` |
| 5 | **UVM Vision v0.1 & v0.2** | `v0.4.0` | `Merged on main (Classification & FCOS Detection)` |
| 6 | **UVM Geometry v0.1** | `v0.5.0` | `Merged on main` |
| 7 | **UVM Trainer v0.1** | `v0.6.0` | `Merged on main` |
| 8 | **UVM Deploy v0.1** | `v0.7.0` | `Merged on main (PR #15)` |
| 9 | **UVM Studio v0.1** | `v0.8.0` | `Not Started` |
| 10 | **UVM Multimodal v0.1** | `v1.0.0` | `Not Started` |

### Vision Capability Status

- **Implemented & Tested:** Image Classification (`UVMClassifier`, `UVMMnistCNN`), Object Detection (`UVMFCOSDetector`), Geometric Measurement (`uvm.geometry`: calibration, edge extraction, line/circle/ellipse fitting, propagated uncertainty, tolerance evaluation).
- **Missing (Not Yet Implemented):** Object Counting, Instance Segmentation, Semantic Segmentation, Keypoint Detection, Object Tracking, Anomaly Detection, Standalone Regression.

---

## Quickstart (`main` — Post-Deploy v0.1)

```powershell
# Run the automated test suite and static checks using the isolated .venv
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check uvm tests examples
.\.venv\Scripts\mypy.exe uvm

# Run the custom CNN benchmark (synthetic 28x28 10-class digits, or local IDX files in datasets/mnist/)
.\.venv\Scripts\python.exe examples/train_mnist_cnn.py --synthetic --epochs 6

# Run the Core v0.2 residual CNN + scheduler + clipping + callbacks + resume verification script
.\.venv\Scripts\python.exe examples/train_core_v0_2.py --epochs 6
```

---

## Project Documentation

- [Agent Entry Point (AGENTS.md)](AGENTS.md)
- [System Architecture](docs/UVM_ARCHITECTURE.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
- [Engineering Standards](docs/ENGINEERING_STANDARDS.md)
- [Testing & Scientific Validation Strategy](docs/TESTING_STRATEGY.md)
- [Dependency & Environment Plan](docs/DEPENDENCY_PLAN.md)
- [Repository & Project Structure](docs/PROJECT_STRUCTURE.md)
- [Core v0.2 Components & Training Guide](docs/CORE_V0_2_GUIDE.md)
- [GPU Foundation & Colab Guide](docs/UVM_GPU_TRAINING_GUIDE.md)
- [Contributing & GitHub Conventions](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
