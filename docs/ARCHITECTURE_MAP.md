# UVM — Architecture Map

**Applies To:** `UVM Core Training Infrastructure Extensions` (`core-training`) and Long-Term Ecosystem Evolution
**Status:** Synchronized with repository branch `core-training`

---

## 1. Subsystem Map (Implemented vs. Planned)

UVM separates foundational runtime contracts, stateless mathematical kernels, stateful neural layers, custom architectures, data loading, optimization/training, evaluation, and future deployment/platform layers.

```mermaid
flowchart TB
    subgraph Implemented["Implemented Subsystems (core-training)"]
        EX["examples/* (MNIST, Core v0.2, GPU Foundation)"] --> ARCH["uvm.architectures (UVMMnistCNN, UVMBackbone, UVMPANNeck)"]
        EX --> DATA["uvm.data (IDX & Synthetic)"]
        EX --> TRAIN["uvm.training (SGD, Adam, AdamW, Schedulers, Callbacks, Trainer, v3 Checkpoints)"]
        EX --> EVAL["uvm.evaluation (evaluate_classifier)"]

        TRAIN -. "legacy default (task=None)" .-> EVAL
        TRAIN -. "legacy default (task=None)" .-> LAYERS["uvm.layers (Linear, Conv2d, Norm, Blocks, Shape, Losses, init)"]
        TRAIN --> CORE["uvm.core (UVMModule, UVMParameter, device, seed, contracts, sampling, exceptions, identity)"]
        EVAL --> LAYERS
        EVAL --> CORE
        ARCH --> LAYERS
        ARCH --> CORE

        LAYERS --> OPS["uvm.ops (linear, conv2d, activations, norm, pool, shape, losses)"]
        LAYERS --> CORE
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

### Implemented Subsystems (`core-training`)

| Package | Responsibility | Owns | Does NOT Own |
| :--- | :--- | :--- | :--- |
| `uvm.core` | Runtime foundation | `UVMModule`, `UVMParameter`, device resolution (`move_batch_to_device`), seeding, `TrainableTaskProtocol`/`TaskStepResult`/`TaskEvalResult` (`contracts.py`), `DeterministicEpochSampler` (`sampling.py`), `UVMError` hierarchy, `model_id` generation | Neural math, training loops, dataset I/O |
| `uvm.ops` | Stateless differentiable math | `linear`, `conv2d`, `relu`, `leaky_relu`, `silu`, `gelu`, `batch_norm2d`, `layer_norm`, `max_pool2d`, `flatten`, `upsample_nearest2d`, `log_softmax`, `cross_entropy_loss` | Parameter storage, state mutation, optimizers |
| `uvm.layers` | Stateful network modules & init | `Linear`, `Conv2d`, activations, `BatchNorm2d`, `LayerNorm`, `ResidualBlock`, `ConvBNAct`, `SPPContext`, `MaxPool2d`, `Flatten`, `UpsampleNearest2d`, `Sequential`, `CrossEntropyLoss`, `init.*` | Training loop, optimizer state, dataset loading |
| `uvm.architectures` | Model compositions | `UVMMnistCNN`, `UVMBackbone` (with registry & complexity report), `UVMPANNeck` | Loss computation, optimization, file serialization |
| `uvm.data` | Dataset parsing & test data | MNIST IDX3/IDX1 binary parsing, synthetic 28x28 batch generation | Model forward pass, metrics, checkpointing |
| `uvm.training` | Optimization, training, checkpoints | `Optimizer` (`param_groups`), `SGD`, `Adam`, `AdamW`, `LRScheduler` / `WarmupLRScheduler`, `clip_grad_*`, `TrainingHistory`, two-phase `CallbackList` / `Callbacks`, `Trainer`, `train_one_epoch`, atomic `v1`/`v2`/`v3` checkpoint & independent bundle saving | Model architecture definition, dataset parsing |
| `uvm.evaluation` | Held-out evaluation | `evaluate_classifier`, `EvaluationResult` (loss, accuracy, per-class accuracy) | Weight updates, gradient computation |

### Reserved Directories (Scheduled for Future Milestones)

- `uvm/tasks/` — **UVM Vision v0.1** & **UVM Geometry v0.1** (classification, detection, segmentation, counting, anomaly, keypoints, tracking, measurement).
- `uvm/geometry/` — **UVM Geometry v0.1** (coordinate math, homography, scale calibration, measurement engine).
- `uvm/api/` — **UVM Trainer v0.1** & **UVM Deploy v0.1** (unified task configs and high-level SDK).
- `uvm/inference/` & `uvm/export/` — **UVM Deploy v0.1** (standalone inference, ONNX export & numerical parity verifier).
- `uvm/platform/` — **UVM Studio v0.1** (FastAPI backend & web UI, created when milestone starts).

---

## 3. UVM vs. PyTorch Engine Boundary

| Component | UVM Implementation | PyTorch Primitive Usage |
| :--- | :--- | :--- |
| Module & Parameter Tree | `UVMModule`, `UVMParameter`, buffer tracking, `state_dict` | Not subclassed (`torch.nn.Module` / `Parameter` rejected) |
| Linear & Conv2d | `uvm.ops.linear` (`matmul`), `uvm.ops.conv2d` (`Tensor.unfold` + grouped `matmul`) | Tensor storage & low-level BLAS/CUDA kernels (`torch.nn.Conv2d` / `Linear` not used) |
| Pooling, Norm & Activations | `uvm.ops.max_pool2d`, `upsample_nearest2d`, `batch_norm2d`, `layer_norm`, activation ops | Tensor elementwise/reduction ops (`torch.nn.*` modules/functional not used) |
| Losses, Optimizers & Schedulers | Log-sum-exp `cross_entropy_loss`, explicit `Optimizer` (`param_groups`), `SGD`, `Adam`, decoupled `AdamW`, `LRScheduler` / `WarmupLRScheduler` | `torch.optim` and `torch.nn` losses/schedulers not used |
| Gradients | Parameter tracking, `zero_grad`, clipping, accumulation, finite checks | `torch.autograd` graph & `.backward()` (initial autograd engine) |

---

## 4. Long-Term Independent Engine Evolution

See [ENGINE_EVOLUTION_ROADMAP.md](ENGINE_EVOLUTION_ROADMAP.md) for the complete 8-engine architecture blueprint (Tensor, Autograd, Computational Graph, Neural Execution, Optimization, Training, Architecture, and Deployment engines). None of the custom autograd or custom IR engines are currently implemented.

