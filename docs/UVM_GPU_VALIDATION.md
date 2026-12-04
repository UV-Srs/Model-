# UVM — GPU Validation Specification

**Milestone:** `UVM GPU Foundation`  
**Test Modules:** [tests/device/test_device_portability.py](file:///C:/UVM/tests/device/test_device_portability.py), [tests/device/test_gpu_foundation.py](file:///C:/UVM/tests/device/test_gpu_foundation.py)

---

## 1. Automated GPU Test Matrix

Every GPU capability has a dedicated automated test marked `@pytest.mark.cuda` (plus CPU-safe unit tests under `@pytest.mark.unit`):

| Test Name | Category | What It Verifies | CPU Host Behavior |
| :--- | :--- | :--- | :--- |
| `test_device_fallback_and_consistency_helpers` | `@pytest.mark.unit` | `allow_cpu_fallback`, `get_module_device`, `ensure_module_device`, `move_to_device`, no-op `.to()` grad preservation, `get_cuda_memory_stats` error on CPU | **Executes & Passes** |
| `test_device_normalization_and_explicit_indices_with_mocked_cuda` | `@pytest.mark.unit` | Canonical `cuda` $\leftrightarrow$ `cuda:<current_device>` normalization, explicit index preservation, CPU vs CUDA mismatch rejection | **Executes & Passes** |
| `test_cuda_and_cuda0_equivalence_in_training_and_eval` | `@pytest.mark.cuda` | Model on `cuda:0` validated, trained (`train_one_epoch`, `Trainer`), and evaluated (`evaluate_classifier`) with `"cuda"` | Skipped (`CUDA device unavailable on host`) |
| `test_cuda_availability_and_device_metadata` | `@pytest.mark.cuda` | `is_cuda_available()`, `resolve_device("cuda")`, `device_name`, `total_memory_bytes > 0` | Skipped (`CUDA device unavailable on host`) |
| `test_cuda_tensor_ops_execution` | `@pytest.mark.cuda` | `conv2d -> relu -> max_pool2d -> linear` forward & `.backward()` on CUDA | Skipped (`CUDA device unavailable on host`) |
| `test_cuda_model_forward_backward_optimizer_and_memory` | `@pytest.mark.cuda` | Randomly initialized `UVMMnistCNN`, `Trainer`, `Adam` on CUDA + `get_cuda_memory_stats` peak tracking & `empty_cuda_cache()` | Skipped (`CUDA device unavailable on host`) |
| `test_cpu_and_cuda_numerical_consistency` | `@pytest.mark.cuda` | Identical weights & inputs on CPU vs. CUDA: logits, loss, parameter gradients, and `SGD` momentum update match within `atol=1e-4, rtol=1e-4` | Skipped (`CUDA device unavailable on host`) |
| `test_cuda_checkpoint_save_and_cross_device_reload` | `@pytest.mark.cuda` | Train on CUDA -> save checkpoint -> reload onto CPU & CUDA -> verify prediction & evaluation equivalence | Skipped (`CUDA device unavailable on host`) |
| `test_module_to_device_runs_on_parameterized_device[cuda]` | `@pytest.mark.cuda` | `UVMModule.to("cuda")` parameter & buffer migration | Skipped (`CUDA device unavailable on host`) |

---

## 2. Executing Validation on a CUDA Machine (Google Colab or NVIDIA Windows)

1. Run the CUDA-only hardware suite and confirm **zero skipped CUDA tests**:
   ```bash
   pytest -m cuda -v
   ```
2. Run the complete regression suite (`unit` + `grad` + `integration` + `convergence` + `device` + `cuda`):
   ```bash
   pytest -v
   ```
3. Execute the standalone GPU training & checkpoint reload example:
   ```bash
   python examples/train_gpu_foundation.py --device cuda --synthetic --epochs 4
   ```
4. Record the observed output of:
   - `nvidia-smi` (GPU model, driver version, VRAM)
   - `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"`
   - Full `pytest -v` summary and peak CUDA memory reported by `examples/train_gpu_foundation.py`.
