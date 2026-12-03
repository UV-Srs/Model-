# Contributing to UVM (Universal Vision Model)

Thank you for contributing to UVM. Because UVM is engineered as a long-term, independent AI model architecture ecosystem, all contributions must adhere strictly to our architectural boundaries, milestone governance, coding standards, and verification gates.

---

## 1. Non-Negotiable Technical Rules

Before writing code, every contributor must respect these core decisions:
- **Zero Pretrained Architectures or Weights:** Never import `torchvision.models`, `timm`, `ultralytics`, `segmentation_models_pytorch`, or pretrained weights into `uvm/`. All models start from random initialization.
- **Custom Engine Components:** Do not subclass `torch.nn.Module` or wrap `torch.optim.*` or `torch.nn.*` loss/layer classes. Use `uvm.core.UVMModule`, `uvm.core.UVMParameter`, `uvm.ops`, `uvm.layers`, and `uvm.training` abstractions.
- **Correctness & Architecture First:** Mathematical correctness, architecture quality, training stability, and accuracy take priority over premature inference-speed micro-optimizations.
- **Model Independence:** Every trained model must persist isolated configs, weights, labels, metadata, and metrics under its own unique `model_id`.

---

## 2. GitHub Milestones & Governance

All issues, pull requests, and roadmap tracking must be assigned to one of the **10 official named milestones**:

1. `UVM Foundation`
2. `UVM Core v0.1`
3. `UVM Core v0.2`
4. `UVM Backbone v0.1`
5. `UVM Vision v0.1`
6. `UVM Geometry v0.1`
7. `UVM Trainer v0.1`
8. `UVM Deploy v0.1`
9. `UVM Studio v0.1`
10. `UVM Multimodal v0.1`

**Milestone Gate Rule:** Work on the next milestone must **not** begin until the active milestone satisfies all acceptance criteria, passes the full test suite, and receives project-owner approval.

---

## 3. Branching & Commit Conventions

### Branch Naming
Keep branches small, focused, and scoped to the active milestone:
- `feat/<milestone-slug>-<short-topic>` (e.g., `feat/core-v0.1-conv2d-layer`)
- `fix/<short-topic>` (e.g., `fix/cross-entropy-nan-guard`)
- `docs/<short-topic>` (e.g., `docs/foundation-architecture`)
- `test/<short-topic>` (e.g., `test/adam-analytical-gradcheck`)

### Commit Messages (Conventional Commits)
Use clear, imperative commit messages:
```text
<type>(<scope>): <short summary>
```
Common types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `build`.  
Example: `feat(layers): implement custom Conv2d with Kaiming uniform initialization`

---

## 4. Pull Request & Review Checklist

Before opening or merging a pull request:
1. **Scope:** Changes belong strictly to the active milestone and do not modify unrelated files.
2. **Standards:** Code follows [docs/ENGINEERING_STANDARDS.md](docs/ENGINEERING_STANDARDS.md) (PEP 8, full public type hints, tensor-shape docstrings, fail-loud error handling, zero hardcoded paths).
3. **Tests:** New/updated tests cover all categories required by [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md), and the **entire regression suite** passes after the final edit.
4. **Honesty in Reporting:** Report only commands and tests actually executed after the final edit, including any skipped hardware-specific checks (e.g., `@pytest.mark.cuda` on CPU-only hosts).
5. **Documentation:** Update docstrings, `docs/`, `README.md`, and `CHANGELOG.md` (`[Unreleased]`) as appropriate.

### Repository Exclusion & `.gitignore` Policy
To keep the repository clean, reproducible, and free of large binary artifacts, `.gitignore` (created in **UVM Core v0.1**) must strictly exclude:
- **Datasets & Raw Data:** `datasets/` (except tracked schema templates or tiny synthetic test fixtures).
- **Trained Models & Weights:** `trained_models/`, `*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `*.bin`.
- **Experiment Logs & Artifacts:** `experiments/`, `*.log`, `runs/`.
- **Environments & Caches:** `.venv/`, `venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `build/`, `dist/`, `*.egg-info/`.
- **OS & Editor Artifacts:** `.DS_Store`, `Thumbs.db`, `.vscode/` (unless shared team settings are explicitly approved).

---

## 5. Semantic Versioning & Release Conventions

UVM separates **Milestone Names** (development goals) from **Release Versions** (shipped software artifacts using [Semantic Versioning](https://semver.org/)):

- `v0.1.0` — Target release for **UVM Core v0.1**
- `v0.2.0` — Target release for **UVM Core v0.2**
- `v0.3.0` — Target release for **UVM Backbone v0.1**
- `v0.4.0` — Target release for **UVM Vision v0.1**
- `v0.5.0` — Target release for **UVM Geometry v0.1**
- `v0.6.0` — Target release for **UVM Trainer v0.1**
- `v0.7.0` — Target release for **UVM Deploy v0.1**
- `v0.8.0` — Target release for **UVM Studio v0.1**
- `v1.0.0` — Target release for **UVM Multimodal v0.1**

### Release Checklist
1. Confirm all milestone acceptance criteria and full regression tests pass on CPU (and CUDA where available).
2. Move `[Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) under the new `[vX.Y.Z]` section referencing the completed milestone name.
3. Update version metadata in `pyproject.toml` and `uvm/__init__.py`.
4. Tag the release commit (`git tag -a vX.Y.Z -m "Release vX.Y.Z (Milestone: <Name>)"`) and publish GitHub release notes summarizing features, verified test scope, breaking changes, and known limitations.
