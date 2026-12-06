# UVM — Universal Vision Model

An independently engineered, modular AI model architecture ecosystem designed from first principles—starting with computer vision and engineered to expand into NLP, audio, and additional modalities.

> **Current Status:** **UVM Core v0.2** (`v0.2.0`, verified `main` commit `f505324`), **UVM GPU Foundation**, and **UVM Core v0.1** (`v0.1.0`) are merged and validated on `main` across local CPU (`78 passed, 24 CUDA skipped`) and physical Google Colab NVIDIA Tesla T4 (`102 passed`, `24 CUDA passed`, `ruff` & `mypy` clean, `max_abs_diff=0.00e+00`). Ready for `v0.2.0` release tagging; **UVM Backbone v0.1** remains `Not Started` pending owner approval. **UVM Foundation** is approved and closed.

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
| 2 | **UVM Core v0.1** | `v0.1.0` | `Merged on main (Release Tag Pending)` |
| 3 | **UVM Core v0.2** | `v0.2.0` | `Validated on main (v0.2.0 Release Ready)` |
| 4 | **UVM Backbone v0.1** | `v0.3.0` | `Not Started` |
| 5 | **UVM Vision v0.1** | `v0.4.0` | `Not Started` |
| 6 | **UVM Geometry v0.1** | `v0.5.0` | `Not Started` |
| 7 | **UVM Trainer v0.1** | `v0.6.0` | `Not Started` |
| 8 | **UVM Deploy v0.1** | `v0.7.0` | `Not Started` |
| 9 | **UVM Studio v0.1** | `v0.8.0` | `Not Started` |
| 10 | **UVM Multimodal v0.1** | `v1.0.0` | `Not Started` |

---

## Quickstart (`UVM Core v0.2` — `v0.2.0`)

```powershell
# Activate the isolated Python 3.11 environment
.\.venv\Scripts\Activate.ps1

# Run the custom CNN benchmark (synthetic 28x28 10-class digits, or local IDX files in datasets/mnist/)
python examples/train_mnist_cnn.py --synthetic --epochs 6

# Run the Core v0.2 residual CNN + scheduler + clipping + callbacks + resume verification script
python examples/train_core_v0_2.py --epochs 6

# Run the automated test suite and static checks
pytest -v
ruff check .
mypy uvm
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
