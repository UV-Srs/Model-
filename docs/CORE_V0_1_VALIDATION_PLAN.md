# UVM Core v0.1 — Outstanding Validation Plan

**Document Status:** Required Before Closing `UVM Core v0.1` (`v0.1.0`) on Hardware/Real Data  
**Current Host Limitation:** Inspected host runs `torch==2.15.0+cpu` with `cuda_avail: False` and no `nvidia-smi` on PATH, and `datasets/mnist/` contains no raw IDX files. Therefore, **real MNIST convergence** and **physical CUDA execution** remain unverified on this host and must **not** be substituted by synthetic tests.

---

## 1. Real MNIST Training from Random Initialization

- **Objective:** Verify `UVMMnistCNN` learns real handwritten digit classification end-to-end from random initialization using UVM's `Conv2d`, `MaxPool2d`, `Linear`, `ReLU`, `CrossEntropyLoss`, and custom `SGD`/`Adam` (zero pretrained weights).
- **Dataset Acquisition & Integrity:**
  - Place official MNIST IDX binary files under `datasets/mnist/`:
    - `train-images-idx3-ubyte` (or `.gz`) — 60,000 samples, `(28, 28)` uint8
    - `train-labels-idx1-ubyte` (or `.gz`) — 60,000 labels in `[0, 9]`
    - `t10k-images-idx3-ubyte` (or `.gz`) — 10,000 samples, `(28, 28)` uint8
    - `t10k-labels-idx1-ubyte` (or `.gz`) — 10,000 labels in `[0, 9]`
  - Verify `load_mnist_idx_dataset(Path("datasets/mnist"))` loads exact counts `(60000, 1, 28, 28)` and `(10000, 1, 28, 28)` without `UVMDataValidationError`.
- **Protocol:**
  - Split `train` into 54,000 train + 6,000 validation; keep `t10k` (10,000 samples) strictly held-out for final test evaluation.
  - Execute: `.\.venv\Scripts\python.exe examples/train_mnist_cnn.py --dataset-dir datasets/mnist --epochs 6 --batch-size 64 --lr 0.002 --seed 42 --device cpu`
- **Acceptance Criteria (Real MNIST):**
  - Training loss decreases monotonically/consistently across epochs with zero `UVMNumericalError`.
  - Held-out `t10k` test accuracy and per-class accuracy (all 10 digits `0`–`9`) recorded directly from `evaluate_classifier`, demonstrating strong generalization (target: $\ge 97\%$ held-out test accuracy on real MNIST within 5–6 epochs) with small train-vs-test overfitting gap.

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
