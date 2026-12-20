# UVM — Verified Dependency Graph

**Applies To:** `UVM Deploy v0.1` (`main`, PR #15 `cf6f69b`)
**Verification Basis:** Direct inspection of every `import` and `from ... import` statement across `uvm/**/*.py` plus `tests/integration/test_trainer_accumulation_and_resume.py` and `test_backbone_architecture_boundaries.py`.

---

## 1. Verified Internal Package DAG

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

    TRAIN --> CORE
    TRAIN -. "legacy default (task=None)" .-> EVAL
    TRAIN -. "legacy default (task=None)" .-> LAYERS

    EVAL --> LAYERS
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
  - `reproducibility.py` -> `uvm.core.device`, `uvm.core.exceptions` (`hashlib`, `json`, `platform`, `random`, `numpy`, `torch`)
  - `validation.py` -> `uvm.core.exceptions` (`torch`)
  - `parameter.py` -> `uvm.core.device`, `uvm.core.exceptions`
  - `module.py` -> `uvm.core.device`, `uvm.core.exceptions`, `uvm.core.parameter`
  - `contracts.py` -> `uvm.core.exceptions`, `uvm.core.module` (`torch`)
  - `sampling.py` -> `uvm.core.exceptions`, `uvm.core.reproducibility` (`torch`)
- `uvm.ops`:
  - `activations.py` -> `uvm.core.exceptions`
  - `shape.py` -> `uvm.core.exceptions`
  - `linear.py` -> `uvm.core.device`, `uvm.core.exceptions`
  - `conv.py` -> `uvm.core.device`, `uvm.core.exceptions`, `uvm.core.validation`
  - `pooling.py` -> `uvm.core.exceptions`, `uvm.core.validation`
  - `normalization.py` -> `uvm.core.device`, `uvm.core.exceptions` (`math`, `torch`)
  - `losses.py` -> `uvm.core.device`, `uvm.core.exceptions`, `uvm.core.validation`
- `uvm.layers`:
  - `init.py` -> `uvm.core.exceptions`, `uvm.core.parameter`
  - `activations.py` -> `uvm.core.exceptions`, `uvm.core.module`, `uvm.ops.activations`
  - `normalization.py` -> `uvm.core.*`, `uvm.layers.init`, `uvm.ops.normalization`
  - `blocks.py` -> `uvm.core.*`, `uvm.layers.{activations,containers,conv,init,normalization}`
  - `containers.py` -> `uvm.core.exceptions`, `uvm.core.module`
  - `linear.py` -> `uvm.core.*`, `uvm.layers.init`, `uvm.ops.linear`
  - `conv.py` -> `uvm.core.*`, `uvm.layers.init`, `uvm.ops.conv`
  - `pooling.py` -> `uvm.core.*`, `uvm.ops.pooling`
  - `shape.py` -> `uvm.core.*`, `uvm.ops.shape`
  - `losses.py` -> `uvm.core.*`, `uvm.ops.losses`
- `uvm.architectures`:
  - `mnist_cnn.py` -> `uvm.core.*`, `uvm.layers`
  - `backbone.py` -> `uvm.core.*`, `uvm.layers`
  - `neck.py` -> `uvm.core.*`, `uvm.layers`, `uvm.architectures.backbone` (`UVMBackbone`, `UVMBackboneConfig`)
- `uvm.data`:
  - `mnist.py` -> `uvm.core.exceptions` (`numpy`, `torch`)
  - `synthetic.py` -> `uvm.core.exceptions`, `uvm.core.reproducibility` (`torch`)
- `uvm.evaluation`:
  - `evaluator.py` -> `uvm.core.*`, `uvm.layers.losses`
- `uvm.training`:
  - `optimizers.py` -> `uvm.core.device`, `uvm.core.exceptions`, `uvm.core.parameter`
  - `schedulers.py` -> `uvm.core.exceptions`, `uvm.training.optimizers`
  - `clipping.py` -> `uvm.core.exceptions`, `uvm.core.module`, `uvm.core.parameter`
  - `history.py` -> `uvm.core.exceptions`, `uvm.core.reproducibility`
  - `checkpoint.py` -> `uvm.core.{exceptions,module,reproducibility}`, `uvm.training.{history,optimizers,schedulers}`
  - `callbacks.py` -> `uvm.core.{exceptions,module,reproducibility}`, `uvm.training.{checkpoint,history,optimizers,schedulers}`
  - `trainer.py` -> `uvm.core.*`, `uvm.evaluation.evaluator`, `uvm.layers.losses`, `uvm.training.{callbacks,clipping,history,optimizers,schedulers}` (*never imports `uvm.tasks` or `uvm.ops`*)

---

## 2. Layering Rules & Detected Boundary Notes

### Strict DAG Invariants
1. `uvm.core` never imports from any sibling or higher `uvm.*` package.
2. `uvm.ops` imports only from `uvm.core` (and internal `uvm.ops._validation`).
3. `uvm.layers` imports only from `uvm.core` and `uvm.ops` (never `uvm.architectures`, `uvm.training`, or `uvm.evaluation`).
4. `uvm.architectures` imports only from `uvm.core` and `uvm.layers` (never `uvm.tasks`, `uvm.training`, `uvm.evaluation`, or `uvm.data`).
5. `uvm.training` depends solely on `uvm.core.contracts.TrainableTaskProtocol` for generic task execution (never importing `uvm.tasks`, `uvm.ops`, or `uvm.data`).
6. `uvm.evaluation` never imports from `uvm.training`.
7. `uvm.inference` never imports `uvm.training`, `uvm.data`, `uvm.instances`, or `uvm.api`; lower packages never import `uvm.inference`.
8. **Zero circular imports** exist across the codebase.

### Resolved Internal Coupling Notes (`uvm/core` Cleanup)
- `parse_pair` and `assert_finite` now live in `uvm.core.validation` (with thin backward-compatible re-exports in `uvm.ops`).
- `calculate_fan_in_and_fan_out` is now a public function in `uvm.layers.init`.
- `Flatten` (`uvm/layers/shape.py`) and `MaxPool2d` (`uvm/layers/pooling.py`) are cleanly separated, as are real MNIST IDX loading (`uvm/data/mnist.py`) and synthetic test data (`uvm/data/synthetic.py`).

---

## 3. External Dependency Classification (`pyproject.toml`)

| Category | Packages | Purpose | Active Currently? |
| :--- | :--- | :--- | :--- |
| **Core Runtime** | `torch==2.15.0`, `numpy==2.2.6` | Tensor memory, hardware dispatch, autograd (`torch`); binary/array interop (`numpy`) | Yes (`torch 2.15.0+cpu`, `numpy 2.2.6`) |
| **Dev & QA (`[dev]`)** | `pytest==9.2.0`, `ruff>=0.8.0`, `mypy>=1.13.0` | Automated testing, PEP 8/lint checks, strict static typing | Yes (`pytest 9.2.0`, `ruff 0.17.6`, `mypy 2.4.1`) |
| **Data & Config (`[data]`)** | `pillow==12.3.0`, `PyYAML==6.0.3` | Image decoding and YAML parsing (**UVM Vision / Trainer v0.1**) | Yes (`Pillow 12.3.0`, `PyYAML 6.0.3`) |
| **Export (`[export]`)** | `safetensors==0.8.0`, `onnx==1.23.2`, `onnxruntime==1.21.1` | Independent weight serialization & ONNX parity (**UVM Deploy v0.1**) | Yes for `onnx==1.23.2`, `onnxruntime==1.21.1`; `safetensors` optional |
| **Platform (`[platform]`)** | `fastapi==0.141.1`, `uvicorn==0.54.0` | Private web API & dashboard (**UVM Studio v0.1**) | Optional / Deferred |

### Explicitly Prohibited Dependencies inside `uvm/`
- `torchvision.models`, `timm`, `ultralytics`, `segmentation_models_pytorch`, `transformers` pretrained architectures/weights.
- `torch.nn.Module`, `torch.nn.Parameter`, `torch.nn.*` layers/losses, and `torch.optim.*` optimizers (only exception: isolated export-only ONNX shim in `uvm/export/onnx.py`).

