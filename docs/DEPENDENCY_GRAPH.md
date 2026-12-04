# UVM — Verified Dependency Graph

**Applies To:** `UVM Core v0.1` (`v0.1.0`)  
**Verification Basis:** Direct inspection of every `import` and `from ... import` statement across `uvm/**/*.py`.

---

## 1. Verified Internal Package DAG (`v0.1.0`)

```mermaid
flowchart TD
    ROOT["uvm (package root)"] --> CORE["uvm.core"]
    EXAMPLES["examples/train_mnist_cnn.py"] --> ARCH["uvm.architectures"]
    EXAMPLES --> DATA["uvm.data"]
    EXAMPLES --> TRAIN["uvm.training"]
    EXAMPLES --> EVAL["uvm.evaluation"]
    EXAMPLES --> LAYERS["uvm.layers"]
    EXAMPLES --> CORE

    ARCH --> LAYERS
    ARCH --> CORE

    TRAIN --> EVAL
    TRAIN --> LAYERS
    TRAIN --> OPS["uvm.ops"]
    TRAIN --> CORE

    EVAL --> LAYERS
    EVAL --> OPS
    EVAL --> CORE

    LAYERS --> OPS
    LAYERS --> CORE

    DATA --> CORE
    OPS --> CORE
```

### Actual Verified File-Level Edges (`uvm/`)
- `uvm.core`:
  - `exceptions.py` -> *(stdlib only)*
  - `device.py` -> `uvm.core.exceptions`
  - `identity.py` -> `uvm.core.exceptions`
  - `reproducibility.py` -> `uvm.core.exceptions` (`numpy`, `torch`)
  - `parameter.py` -> `uvm.core.device`, `uvm.core.exceptions`
  - `module.py` -> `uvm.core.device`, `uvm.core.exceptions`, `uvm.core.parameter`
- `uvm.ops`:
  - `_validation.py` -> `uvm.core.exceptions`
  - `activations.py` -> `uvm.core.exceptions`
  - `shape.py` -> `uvm.core.exceptions`
  - `linear.py` -> `uvm.core.device`, `uvm.core.exceptions`
  - `conv.py` -> `uvm.core.device`, `uvm.core.exceptions`, `uvm.ops._validation`
  - `pooling.py` -> `uvm.core.exceptions`, `uvm.ops._validation`
  - `losses.py` -> `uvm.core.device`, `uvm.core.exceptions`
- `uvm.layers`:
  - `init.py` -> `uvm.core.exceptions`, `uvm.core.parameter`
  - `activations.py` -> `uvm.core.module`, `uvm.ops.activations`
  - `containers.py` -> `uvm.core.exceptions`, `uvm.core.module`
  - `linear.py` -> `uvm.core.*`, `uvm.layers.init`, `uvm.ops.linear`
  - `conv.py` -> `uvm.core.*`, `uvm.layers.init`, `uvm.ops._validation`, `uvm.ops.conv`
  - `pooling.py` -> `uvm.core.*`, `uvm.ops._validation`, `uvm.ops.pooling`, `uvm.ops.shape`
  - `losses.py` -> `uvm.core.*`, `uvm.ops.losses`
- `uvm.architectures`:
  - `mnist_cnn.py` -> `uvm.core.*`, `uvm.layers`
- `uvm.data`:
  - `mnist.py` -> `uvm.core.exceptions`, `uvm.core.reproducibility`
- `uvm.evaluation`:
  - `evaluator.py` -> `uvm.core.*`, `uvm.layers.losses`, `uvm.ops.losses`
- `uvm.training`:
  - `optimizers.py` -> `uvm.core.exceptions`, `uvm.core.parameter`
  - `checkpoint.py` -> `uvm.core.exceptions`, `uvm.core.module`, `uvm.training.optimizers`
  - `trainer.py` -> `uvm.core.*`, `uvm.evaluation.evaluator`, `uvm.layers.losses`, `uvm.ops.losses`, `uvm.training.optimizers`

---

## 2. Layering Rules & Detected Boundary Notes

### Strict DAG Invariants
1. `uvm.core` never imports from any sibling or higher `uvm.*` package.
2. `uvm.ops` imports only from `uvm.core` (and internal `uvm.ops._validation`).
3. `uvm.layers` imports only from `uvm.core` and `uvm.ops` (never `uvm.architectures`, `uvm.training`, or `uvm.evaluation`).
4. `uvm.architectures` imports only from `uvm.core` and `uvm.layers` (never `uvm.training`, `uvm.evaluation`, or `uvm.data`).
5. `uvm.evaluation` never imports from `uvm.training`.
6. **Zero circular imports** exist across the codebase.

### Observed Internal Coupling Notes (Tracked for Cleanup Approval)
- `uvm.layers.conv` and `uvm.layers.pooling` currently import the private `uvm.ops._validation.parse_pair` helper across the `ops -> layers` package boundary.
- `uvm.layers.conv` and `uvm.layers.linear` import the private `_calculate_fan_in_and_fan_out` helper from `uvm.layers.init`.
- `uvm.training.trainer` and `uvm.evaluation.evaluator` import `assert_finite` from `uvm.ops.losses`, even though finite-value checking is a general numerical guard rather than loss-specific.

---

## 3. External Dependency Classification (`pyproject.toml`)

| Category | Packages | Purpose | Active in `v0.1.0`? |
| :--- | :--- | :--- | :--- |
| **Core Runtime** | `torch==2.15.0`, `numpy==2.2.6` | Tensor memory, hardware dispatch, autograd (`torch`); binary/array interop (`numpy`) | Yes (`torch 2.15.0+cpu`, `numpy 2.2.6`) |
| **Dev & QA (`[dev]`)** | `pytest==9.2.0`, `ruff>=0.8.0`, `mypy>=1.13.0` | Automated testing, PEP 8/lint checks, strict static typing | Yes (`pytest 9.2.0`, `ruff 0.17.6`, `mypy 2.4.1`) |
| **Data & Config (`[data]`)** | `pillow==12.3.0`, `PyYAML==6.0.3`, `pydantic==2.11.10` | Image decoding and YAML/schema validation (**UVM Trainer v0.1**) | Optional / Deferred |
| **Export (`[export]`)** | `safetensors==0.8.0`, `onnx==1.23.2`, `onnxruntime==1.21.1` | Independent weight serialization & ONNX parity (**UVM Deploy v0.1**) | Optional / Deferred |
| **Platform (`[platform]`)** | `fastapi==0.141.1`, `uvicorn==0.54.0` | Private web API & dashboard (**UVM Studio v0.1**) | Optional / Deferred |

### Explicitly Prohibited Dependencies inside `uvm/`
- `torchvision.models`, `timm`, `ultralytics`, `segmentation_models_pytorch`, `transformers` pretrained architectures/weights.
- `torch.nn.Module`, `torch.nn.Parameter`, `torch.nn.*` layers/losses, and `torch.optim.*` optimizers.

