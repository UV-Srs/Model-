# UVM — GPU Foundation Architecture & Environment Report

**Milestone:** `UVM GPU Foundation` (`Merged into main`)  
**Scope:** Prepare UVM's device, memory telemetry, safe transfer, optimizer/trainer device-consistency, and test infrastructure for NVIDIA GPU training—without implementing any detector architecture or pretrained framework wrappers yet.

---

## 1. Observed Local Host Environment (`2026-12-04`)

Verified directly on the local Windows workspace (`C:\UVM`):

| Component | Observed Value | Status |
| :--- | :--- | :--- |
| **Operating System** | `Windows-10-10.0.26300-SP0` | CPU host |
| **Python Runtime** | `Python 3.11.9` (`.venv`) | Active |
| **PyTorch Build** | `torch==2.15.0+cpu` (`torch.version.cuda=None`) | CPU-only wheel installed |
| **cuDNN** | `None` (`torch.backends.cudnn.is_available() == False`) | Not built in CPU wheel |
| **NVIDIA Driver / `nvidia-smi`** | Not present on PATH or standard Windows NVSMI locations | No GPU driver detected |
| **CUDA Device Availability** | `torch.cuda.is_available() == False`, `device_count=0` | Hardware unavailable locally |

> **Verification Honesty Rule:** Because CUDA hardware and a CUDA-enabled PyTorch build are unavailable on the local Windows host, **CUDA execution is NOT physically verified locally**. Historical Tesla T4 checks passed on `uvm/gpu-foundation` prior to merge; post-merge CUDA verification on `main` must be re-executed in Google Colab or on a compatible Windows NVIDIA machine. All `@pytest.mark.cuda` tests skip transparently on CPU-only hosts.

---

## 2. Multi-Project Detection Readiness Model

Future detection applications (e.g., **seatbelt detection**, **PPE detection**, **pipe counting**) will share UVM's upcoming detection architecture (`UVM Detector Architecture` milestone) while maintaining **strict per-project isolation**:

```text
trained_models/
├── uvm_det_seatbelt_<timestamp>_<id>/
│   ├── model_config.json
│   ├── architecture_config.json
│   ├── labels.json                  # Project-specific classes (e.g., seatbelt_on, seatbelt_off)
│   ├── preprocessing_config.json
│   ├── training_metadata.json
│   ├── evaluation_metrics.json
│   └── checkpoints/model.pt
├── uvm_det_ppe_<timestamp>_<id>/
│   └── ...
└── uvm_det_pipe_counting_<timestamp>_<id>/
    └── ...
```

- Every project uses its own `model_id`, dataset directory, label mapping, training hyperparameters, evaluation metrics, and atomic checkpoints—never overwriting another project's artifacts.
- Zero pretrained backbones or external frameworks (`ultralytics`, `torchvision.models`, `timm`) will be used; all UVM detectors initialize randomly.

---

## 3. UVM Device & CUDA Infrastructure (`main`)

### Implemented Capabilities
- **Strict Selection, Canonical Normalization & Optional Fallback (`uvm.core.device`):**
  - `normalize_device` and `devices_match` normalize `"cuda"` (unindexed) to `cuda:<current_device>` when CUDA is available, keep `"cpu"` canonical as `torch.device("cpu")`, and preserve explicit indices (e.g., `"cuda:0"`, `"cuda:1"`) without changing global CUDA state.
  - `device=None` or `"auto"` selects canonical `cuda:<current_device>` when available and falls back to `"cpu"`.
  - Explicit `"cuda[:idx]"` validates `torch.cuda.is_available()` and index bounds, raising `UVMDeviceError` when unavailable—unless `allow_cpu_fallback=True` is passed explicitly.
- **Rich Telemetry (`get_device_info`):**
  - Reports PyTorch version, `cuda_built_version`, `cuda_available`, `cuda_device_count`, `cudnn_available`, `cudnn_version`, and (on CUDA) `device_name`, `total_memory_bytes`, `compute_capability`, and `multi_processor_count`.
- **GPU Memory Monitoring (`get_cuda_memory_stats`, `reset_cuda_peak_memory_stats`, `empty_cuda_cache`):**
  - Exposes `allocated_bytes`, `reserved_bytes`, `max_allocated_bytes`, `free_bytes`, and `total_bytes` via PyTorch CUDA allocator stats.
- **Model & Tensor Consistency (`get_module_device`, `ensure_module_device`, `ensure_model_and_tensors_on_same_device`):**
  - Detects mixed-device parameters/buffers inside any `UVMModule` and catches model-vs-input device mismatches before forward execution (`UVMDeviceError`).
- **Safe Transfers & OOM Error Handling (`move_to_device`, `UVMParameter.to`, `UVMModule.to`, `Optimizer.to`):**
  - Recursively moves tensors, `UVMParameter`, `UVMModule`, and nested containers with optional `non_blocking=True` and wraps `torch.cuda.OutOfMemoryError` into `UVMDeviceError` with memory telemetry.
  - Preserves existing parameter gradients on no-op `.to(same_device)` calls.
  - `Trainer.__init__` automatically synchronizes `optimizer.to(self.device)` alongside `model.to(self.device)`.
- **Cross-Device Checkpointing (`load_checkpoint(..., device=...)`):**
  - Always loads checkpoint tensors onto CPU first (`weights_only=True`) and transfers cleanly onto the requested target `device` (`"cpu"` or `"cuda[:idx]"`).
- **CUDA Reproducibility (`set_seed(seed, deterministic=True)`):**
  - Seeds CUDA RNGs (`torch.cuda.manual_seed_all`) and configures `torch.backends.cudnn.deterministic = True` / `benchmark = False` when `deterministic=True` is explicitly requested.

### CUDA Compatibility Issues Identified & Resolved During Inspection
1. **Optimizer State Desynchronization:** Previously, moving a resumed model to CUDA left `SGD` `momentum_buffer` and `Adam` `exp_avg`/`exp_avg_sq` tensors on CPU. Resolved via `Optimizer.to(device)` and `Trainer.__init__` calling `optimizer.to(self.device)`.
2. **Implicit Evaluator/Trainer Device Mismatch:** Previously, calling `evaluate_classifier(model, ...)` or `train_one_epoch(model, ...)` with `device=None` on a GPU host could send batches to CUDA while the model sat on CPU (or vice versa). Resolved via `ensure_module_device(model, device)`.
3. **No-Op `.to()` Clearing Gradients:** Previously, `UVMParameter.to("cpu")` on an already-CPU parameter detached and wiped `.grad`. Resolved by early-returning `self` when target device and dtype already match.
