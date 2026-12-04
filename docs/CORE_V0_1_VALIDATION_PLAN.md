# UVM Core v0.1 — Outstanding Validation Plan

**Document Status:** Real MNIST CPU Validation Completed (`2026-12-04`); CUDA Hardware Validation Remaining  
**Current Host Limitation:** Inspected host runs `torch==2.15.0+cpu` with `cuda_avail: False` and no `nvidia-smi` installed. Therefore, **physical CUDA execution**, **CPU-vs-CUDA numerical parity**, and **cross-device checkpoint reproducibility** remain unverified on GPU hardware and must not be claimed as verified.

---

## 1. Real MNIST Training from Random Initialization (`Completed on CPU`)

- **Objective:** Verify `UVMMnistCNN` learns real handwritten digit classification end-to-end from random initialization using UVM's `Conv2d`, `MaxPool2d`, `Linear`, `ReLU`, `CrossEntropyLoss`, and custom `Adam` (zero pretrained weights).
- **Dataset Acquisition & Integrity (`datasets/mnist/`):**
  - Source: `https://storage.googleapis.com/cvdf-datasets/mnist/`
  - Loaded via custom `uvm.data.mnist.load_mnist_idx_dataset`:
    - `train-images-idx3-ubyte.gz` (`9,912,422` bytes) & `train-labels-idx1-ubyte.gz` (`28,881` bytes) — 60,000 samples split into `54,000` train + `6,000` validation.
    - `t10k-images-idx3-ubyte.gz` (`1,648,877` bytes) & `t10k-labels-idx1-ubyte.gz` (`4,542` bytes) — `10,000` held-out test samples.
- **Observed CPU Results (`UVMMnistCNN(1, 10, 16, 64)`, `105,866` params, `Adam(lr=0.002)`, `batch_size=64`, `epochs=5`, `seed=42`):**
  - Epoch 1/5: `train_loss=0.2218`, `train_acc=0.9317` | `val_loss=0.0734`, `val_acc=0.9807`
  - Epoch 5/5: `train_loss=0.0259`, `train_acc=0.9917` | `val_loss=0.0588`, `val_acc=0.9830`
  - Held-out `t10k` test (`10,000` samples): `test_loss=0.0418`, **`test_accuracy=0.9873` (`98.73%`)**, total training time `141.71s`.
  - Reloading `trained_models/uvm_cls_mnist_cnn_20261204_154805_e44f2532/checkpoints/model.pt` into a fresh `UVMMnistCNN` reproduced exact `test_loss=0.0418` and `test_accuracy=0.9873`.

---

## 2. CUDA Execution on Compatible Physical GPU Hardware

- **Objective:** Verify every UVM module, op, loss, optimizer, training loop, and `UVMMnistCNN` executes cleanly on physical NVIDIA CUDA hardware.
- **Environment Setup (on CUDA host):**
  - Verify NVIDIA driver compatibility with CUDA 13.2/13.4 via `nvidia-smi`.
  - Provision isolated `.venv` using official PyTorch 2.15.0 CUDA index (`https://download.pytorch.org/whl/cu132` or `cu134`) as documented in [DEPENDENCY_PLAN.md](DEPENDENCY_PLAN.md).
  - Verify `resolve_device("cuda")` returns `torch.device("cuda", 0)` without raising `UVMDeviceError`.
- **Test Execution:**
  - Run `.\.venv\Scripts\pytest.exe -v` on the CUDA host and verify **zero** `@pytest.mark.cuda` skips (all 8 previously skipped CUDA tests plus new CUDA integration tests must pass).
  - Run `examples/train_mnist_cnn.py --dataset-dir datasets/mnist --device cuda --epochs 6`.

---

## 3. CPU and CUDA Numerical Consistency

- **Objective:** Confirm `UVMMnistCNN`, `Conv2d`, `MaxPool2d`, `Linear`, `CrossEntropyLoss`, `SGD`, and `Adam` produce numerically consistent forward logits, losses, gradients, and parameter updates across CPU and CUDA.
- **Verification Procedure:**
  1. Initialize identical `UVMMnistCNN` weights on CPU (`set_seed(42)`), clone state dict to CUDA copy.
  2. Feed identical deterministic input batch `(N, 1, 28, 28)` and targets `(N,)` to both CPU and CUDA models.
  3. Assert forward logits match within floating-point tolerance (`torch.allclose(logits_cpu, logits_cuda.cpu(), atol=1e-5, rtol=1e-5)`).
  4. Assert `CrossEntropyLoss`, parameter `.grad` tensors after `loss.backward()`, and parameter values after 1 `Adam` and 1 `SGD` step match within `atol=1e-5, rtol=1e-5`.

---

## 4. Cross-Device & Single-Device Checkpoint Reproducibility

- **Objective:** Verify checkpoints saved from CPU or CUDA load cleanly on either device and reproduce identical predictions and resumed training trajectories.
- **Verification Procedure:**
  1. Train model on CUDA, save checkpoint (`save_checkpoint` / `save_independent_model`), verify stored tensors in checkpoint are detached CPU tensors.
  2. Load checkpoint into a fresh `UVMMnistCNN` on CPU and verify forward predictions match `cuda_logits.cpu()` within `atol=1e-5, rtol=1e-5` (and `atol=0, rtol=0` when saved on CPU and loaded on CPU).
  3. Resume optimizer state (`SGD` momentum buffer / `Adam` $m_t, v_t$, step counter) for 3 additional deterministic steps and verify identical loss curve against un-interrupted training.
