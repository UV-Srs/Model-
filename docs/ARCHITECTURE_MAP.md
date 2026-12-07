# UVM — Architecture Map

**Applies To:** `UVM Core v0.1` (`v0.1.0`) and Long-Term Ecosystem Evolution  
**Status:** Synchronized with repository commit state (`v0.1.0`)

---

## 1. Subsystem Map (Implemented vs. Planned)

UVM separates foundational runtime contracts, stateless mathematical kernels, stateful neural layers, custom architectures, data loading, optimization/training, evaluation, and future deployment/platform layers.

```mermaid
flowchart TB
    subgraph Implemented["Implemented in UVM Core v0.1 (v0.1.0)"]
        EX["examples/train_mnist_cnn.py"] --> ARCH["uvm.architectures (UVMMnistCNN)"]
        EX --> DATA["uvm.data (IDX & Synthetic)"]
        EX --> TRAIN["uvm.training (SGD, Adam, Trainer, Checkpoint)"]
        EX --> EVAL["uvm.evaluation (evaluate_classifier)"]

        TRAIN --> EVAL
        TRAIN --> LAYERS["uvm.layers (Linear, Conv2d, ReLU, MaxPool2d, Flatten, Sequential, CrossEntropyLoss, init)"]
        EVAL --> LAYERS
        ARCH --> LAYERS

        LAYERS --> OPS["uvm.ops (linear, conv2d, relu, max_pool2d, flatten, log_softmax, cross_entropy_loss)"]
        LAYERS --> CORE["uvm.core (UVMModule, UVMParameter, device, seed, exceptions, identity)"]
        OPS --> CORE
        DATA --> CORE
    end

    subgraph Planned["Planned Skeletons (Not Yet Implemented)"]
        TASKS["uvm.tasks (UVM Vision v0.1 / Geometry v0.1)"]
        GEOM["uvm.geometry (UVM Geometry v0.1)"]
        API["uvm.api (UVM Trainer v0.1 / Deploy v0.1)"]
        INF["uvm.inference (UVM Deploy v0.1)"]
        EXP["uvm.export (UVM Deploy v0.1)"]
        PLAT["uvm.platform (UVM Studio v0.1)"]
        AUTO["uvm.autograd (Future Independent Autograd)"]
    end
```

---

## 2. Subsystem Responsibilities

### Implemented Subsystems (`v0.1.0`)

| Package | Responsibility | Owns | Does NOT Own |
| :--- | :--- | :--- | :--- |
| `uvm.core` | Runtime foundation | `UVMModule`, `UVMParameter`, device resolution (`move_batch_to_device`), seeding, `TrainableTaskProtocol`/`TaskStepResult`/`TaskEvalResult` (`contracts.py`), `DeterministicEpochSampler` (`sampling.py`), `UVMError` hierarchy, `model_id` generation | Neural math, training loops, dataset I/O |
| `uvm.ops` | Stateless differentiable math | `linear`, `conv2d`, `relu`, `max_pool2d`, `flatten`, `log_softmax`, `cross_entropy_loss`, `assert_finite` | Parameter storage, state mutation, optimizers |
| `uvm.layers` | Stateful network modules & init | `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Sequential`, `CrossEntropyLoss`, `init.*` | Training loop, optimizer state, dataset loading |
| `uvm.architectures` | Model compositions | `UVMMnistCNN` (custom CNN built from UVM layers) | Loss computation, optimization, file serialization |
| `uvm.data` | Dataset parsing & test data | MNIST IDX3/IDX1 binary parsing, synthetic 28x28 batch generation | Model forward pass, metrics, checkpointing |
| `uvm.training` | Optimization, training, checkpoints | `Optimizer`, `SGD`, `Adam`, `Trainer`, `train_one_epoch`, atomic checkpoint & independent bundle saving | Model architecture definition, dataset parsing |
| `uvm.evaluation` | Held-out evaluation | `evaluate_classifier`, `EvaluationResult` (loss, accuracy, per-class accuracy) | Weight updates, gradient computation |

### Reserved Directories (Scheduled for Future Milestones)

- `uvm/tasks/` — **UVM Vision v0.1** & **UVM Geometry v0.1** (classification, detection, segmentation, counting, anomaly, keypoints, tracking, measurement).
- `uvm/geometry/` — **UVM Geometry v0.1** (coordinate math, homography, scale calibration, measurement engine).
- `uvm/api/` — **UVM Trainer v0.1** & **UVM Deploy v0.1** (unified task configs and high-level SDK).
- `uvm/inference/` & `uvm/export/` — **UVM Deploy v0.1** (standalone inference, ONNX export & numerical parity verifier).
- `uvm/platform/` — **UVM Studio v0.1** (FastAPI backend & web UI, created when milestone starts).

---

## 3. UVM vs. PyTorch Engine Boundary (`v0.1.0`)

| Component | UVM Implementation | PyTorch Primitive Usage |
| :--- | :--- | :--- |
| Module & Parameter Tree | `UVMModule`, `UVMParameter`, buffer tracking, `state_dict` | Not subclassed (`torch.nn.Module` / `Parameter` rejected) |
| Linear & Conv2d | `uvm.ops.linear` (`matmul`), `uvm.ops.conv2d` (`Tensor.unfold` + grouped `matmul`) | Tensor storage & low-level BLAS/CUDA kernels (`torch.nn.Conv2d` / `Linear` not used) |
| Pooling & Activations | `uvm.ops.max_pool2d` (`Tensor.unfold` + `max`), `uvm.ops.relu` (`clamp_min`) | Tensor elementwise/reduction ops |
| Losses & Optimizers | Log-sum-exp `cross_entropy_loss`, explicit `SGD` & `Adam` state & updates | `torch.optim` and `torch.nn` losses not used |
| Gradients | Parameter tracking, `zero_grad`, finite checks | `torch.autograd` graph & `.backward()` (`v0.1.0` initial engine) |

---

## 4. Long-Term Independent Engine Evolution

See [ENGINE_EVOLUTION_ROADMAP.md](ENGINE_EVOLUTION_ROADMAP.md) for the complete 8-engine architecture blueprint (Tensor, Autograd, Computational Graph, Neural Execution, Optimization, Training, Architecture, and Deployment engines). None of the custom autograd or custom IR engines are implemented in `v0.1.0`.

