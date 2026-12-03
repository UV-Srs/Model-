# UVM — Dependency & Environment Plan

**Document Status:** UVM Foundation (Proposed for Review)

---

## 1. Observed Host Environment Baseline

Inspected directly in workspace `C:\UVM` on `2026-12-03`:

| Component | Observed Value | Notes |
| :--- | :--- | :--- |
| **Operating System** | `Windows-10-10.0.26300-SP0` | 12 logical CPUs |
| **Default Python** | `Python 3.11.9` (`C:\Users\SRS1\AppData\Local\Programs\Python\Python311\python.exe`) | Python 3.13 also present on PATH |
| **Env / Package Tools** | `pip 26.3`, `uv` (`C:\Users\SRS1\.local\bin\uv.exe`) | `conda` not found |
| **PyTorch** | `torch 2.15.0+cpu` (`cuda_built: None`, `cuda_avail: False`) | CPU-only build currently installed |
| **GPU / NVIDIA CLI** | `nvidia-smi` not found in PATH | WMI query blocked in sandbox; treat host as CPU-only unless CUDA setup is explicitly provisioned |
| **Scientific / Vision** | `numpy 2.2.6`, `pillow 12.3.0`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `torchvision 0.29.2` | `torchvision` must **not** be used for model architectures or pretrained weights |
| **Export / Serialization** | `onnx 1.23.2`, `onnxruntime 1.21.1`, `safetensors 0.8.0`, `PyYAML 6.0.3`, `pydantic 2.11.10` | Ready for `UVM Trainer v0.1` & `UVM Deploy v0.1` |
| **Platform (Future)** | `fastapi 0.141.1`, `uvicorn 0.54.0` | Deferred to `UVM Studio v0.1` |
| **Testing** | `pytest 9.2.0` | Installed and available |
| **Static Analysis / Lint** | `ruff`, `mypy`, `flake8`, `black` **not installed** | Recommended to add in `.venv` `[dev]` extras in `UVM Core v0.1` |

---

## 2. Dependency Philosophy & Isolation

- **Minimal Core Dependencies:** Core `uvm` (**UVM Core v0.1** through **UVM Backbone v0.1**) depends strictly on `torch` and `numpy`. Image file decoding (`pillow`) is deferred to `[data]` (**UVM Trainer v0.1**+) so the core neural engine has zero unnecessary imaging dependencies.
- **Project Virtual Environment:** Create a dedicated workspace `.venv` pinned to **Python 3.11.9** (matching the verified installed stack) so global system packages never drift or pollute UVM dependencies.
- **Explicit Exclusion Policy:** Packages such as `timm`, `ultralytics`, `segmentation_models_pytorch`, `transformers`, and `torchvision.models` are strictly excluded from UVM dependencies.

---

## 3. Planned Dependency Tiers (`pyproject.toml`)

### Core Runtime (`[project.dependencies]` — `UVM Core v0.1` through `UVM Vision v0.1`)
- `torch==2.15.0` (CPU wheel on CPU hosts, or CUDA-enabled build on CUDA hosts; requires `Python >= 3.11`)
- `numpy==2.2.6` (`Requires-Python >= 3.10`, zero runtime transitive deps)

### Development & Quality (`[project.optional-dependencies].dev` — `UVM Core v0.1`+)
- `pytest==9.2.0` (`Requires-Python >= 3.10`)
- `ruff` (recommended for PEP 8 formatting & lint checks)
- `mypy` (recommended for static type checking)

### Data & Configuration (`[project.optional-dependencies].data` — `UVM Trainer v0.1`+)
- `pillow==12.3.0` (`Requires-Python >= 3.10`, deferred until image file loading)
- `PyYAML==6.0.3` (`Requires-Python >= 3.8`)
- `pydantic==2.11.10` (`Requires-Python >= 3.9`)

### Export & Verification (`[project.optional-dependencies].export` — `UVM Deploy v0.1`+)
- `safetensors==0.8.0` (`Requires-Python >= 3.10`)
- `onnx==1.23.2` (`Requires-Python >= 3.10`, requires `numpy>=1.23.2`)
- `onnxruntime==1.21.1` (`Requires-Python >= 3.10`, requires `numpy>=1.21.6`)

### Platform Web UI & API (`[project.optional-dependencies].platform` — `UVM Studio v0.1`)
- `fastapi==0.141.1` (`Requires-Python >= 3.10`)
- `uvicorn==0.54.0` (`Requires-Python >= 3.10`)

### Verified Compatibility Matrix (Windows x86_64 + Python 3.11.9)
- Verified from installed package metadata and official PyTorch 2.15.0 distribution rules:
  - `torch 2.15.0` requires `Python >= 3.11` (Python 3.10 dropped). Python 3.11.9 (`cp311`) is supported on Windows for both CPU and CUDA wheels.
  - `torch 2.15.0+cpu` and `numpy 2.2.6` interoperate cleanly (`torch.from_numpy` verified).
  - `onnx 1.23.2` and `onnxruntime 1.21.1` import and initialize (`CPUExecutionProvider`) alongside `numpy 2.2.6` on Python 3.11.9 Windows.
  - Prebuilt PyTorch 2.15.0 CUDA binaries drop CUDA 12.6 and earlier; official Windows/Linux CUDA wheels target **CUDA 13.2** (`cu132`, default) and **CUDA 13.4** (`cu134`).

---

## 4. Separate CPU vs. CUDA Environment Setup

Because PyTorch distributes CPU and CUDA wheels from separate package indexes, CPU and CUDA environments are documented and pinned separately.

### Option A: CPU Environment (Verified on Current Host)
```powershell
uv venv .venv --python 3.11.9
.\.venv\Scripts\Activate.ps1
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install numpy==2.2.6 pytest==9.2.0
```

### Option B: CUDA Environment (For Machines with Compatible NVIDIA GPU + Driver)
1. Verify driver and supported CUDA runtime via `nvidia-smi`.
2. Select the official PyTorch 2.15.0 CUDA wheel index (`cu132` default, or `cu134` where supported by the NVIDIA driver; note that PyTorch 2.15.0 dropped prebuilt wheels for CUDA 12.6 and below):
```powershell
uv venv .venv --python 3.11.9
.\.venv\Scripts\Activate.ps1
uv pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
uv pip install numpy==2.2.6 pytest==9.2.0
```
3. Verify CUDA visibility before running GPU tests:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```

---

## 5. Compatibility & Environment Risks

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **CPU-only PyTorch on current host** | CUDA code paths cannot be hardware-executed on this machine | Write device-agnostic code (`resolve_device()`), run all tests on CPU, and mark CUDA-specific hardware tests `@pytest.mark.cuda` so they skip explicitly rather than failing or faking passes |
| **Missing `ruff` / `mypy`** | Automated formatting & type checks cannot run until installed | Install `ruff` and `mypy` into `.venv` during `UVM Core v0.1` setup (or confirm offline/wheel availability) |
| **Python 3.11 vs 3.13 on PATH** | Invoking bare `python` outside `.venv` could mismatch dependencies | Pin `requires-python = ">=3.11,<3.13"` (or `>=3.11`) and execute all commands inside `.venv` |
| **MNIST dataset acquisition offline/sandboxed** | `UVM Core v0.1` MNIST tests could fail if network access is disabled | Provide deterministic synthetic MNIST-shaped tests in CI + support loading local IDX binary files under `datasets/mnist/` without requiring internet access |
