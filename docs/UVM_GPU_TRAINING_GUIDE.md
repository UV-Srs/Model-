# UVM — GPU Training Guide (Google Colab & Windows NVIDIA)

This guide provides the exact commands to validate and run UVM GPU training on **Google Colab (NVIDIA GPU)** and on a **compatible Windows NVIDIA workstation**.

---

## 1. Google Colab GPU Training Setup

1. **Enable GPU Runtime in Colab:**  
   `Runtime -> Change runtime type -> Hardware accelerator: T4 GPU` (or L4 / A100).

2. **Inspect Colab GPU Hardware & PyTorch CUDA Build:**
   ```python
   !nvidia-smi
   import sys, torch
   print("Python:", sys.version.split()[0])
   print("PyTorch:", torch.__version__, "CUDA built:", torch.version.cuda)
   print("CUDA available:", torch.cuda.is_available())
   if torch.cuda.is_available():
       print("GPU:", torch.cuda.get_device_name(0))
   ```

3. **Clone Repository and Checkout `uvm/gpu-foundation`:**
   ```bash
   !git clone https://github.com/UV-Srs/Model-.git /content/UVM
   %cd /content/UVM
   !git checkout uvm/gpu-foundation
   ```

4. **Install UVM in Editable Mode & Dev Tools (using Colab's preinstalled CUDA PyTorch):**
   ```bash
   !pip install --no-deps -e .
   !pip install -q pytest ruff mypy
   ```
   *(If Colab's default Python or PyTorch version differs from `>=3.11` / `torch 2.15`, inspect `python --version` and `torch.__version__` first before reinstalling `torch` so you keep Colab's matching CUDA wheel.)*

5. **Run All CUDA & Full Regression Tests:**
   ```bash
   !pytest -m cuda -v
   !pytest -v
   ```

6. **Run GPU Foundation Training & Checkpoint Reload Validation:**
   ```bash
   !python examples/train_gpu_foundation.py --device cuda --synthetic --epochs 4
   ```
   To run on real MNIST IDX files in Colab (after placing the 4 `.gz` files in `datasets/mnist/`):
   ```bash
   !mkdir -p datasets/mnist
   !curl -L -o datasets/mnist/train-images-idx3-ubyte.gz https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
   !curl -L -o datasets/mnist/train-labels-idx1-ubyte.gz https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
   !curl -L -o datasets/mnist/t10k-images-idx3-ubyte.gz https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
   !curl -L -o datasets/mnist/t10k-labels-idx1-ubyte.gz https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz
   !python examples/train_gpu_foundation.py --device cuda --dataset-dir datasets/mnist --epochs 6
   ```

---

## 2. Windows NVIDIA Workstation Setup

1. **Verify NVIDIA Driver & Supported CUDA Version:**
   ```powershell
   nvidia-smi
   ```

2. **Create Isolated Python 3.11 `.venv` with Official PyTorch 2.15.0 CUDA Wheel (`cu132` or `cu134`):**
   ```powershell
   uv venv .venv --python 3.11.9
   .\.venv\Scripts\Activate.ps1
   uv pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
   uv pip install numpy==2.2.6 pytest==9.2.0 ruff mypy
   uv pip install --no-build-isolation --no-deps -e .
   ```

3. **Verify CUDA Visibility & Run Tests:**
   ```powershell
   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
   pytest -m cuda -v
   pytest -v
   ruff check uvm tests examples
   mypy uvm
   ```

4. **Run GPU Training Example:**
   ```powershell
   python examples/train_gpu_foundation.py --device cuda --synthetic --epochs 4
   ```
   *(On CPU-only hosts, use `--device auto` or `--device cuda --allow-cpu-fallback` to verify the pipeline safely on CPU.)*
