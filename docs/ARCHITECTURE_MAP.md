# UVM — Architecture Map

**Applies To:** `UVM Deploy v0.1` (`main`, PR #15 `cf6f69b`) and Long-Term Ecosystem Evolution
**Status:** Synchronized with `main` post-PR #15

---

## 1. Subsystem Map (Implemented vs. Planned)

UVM separates foundational runtime contracts, stateless mathematical kernels, stateful neural layers, custom architectures, Vision/Geometry contracts, dataset/training orchestration, independent model instances, evaluation diagnostics, deployment export, standalone inference, and high-level public APIs.

```mermaid
flowchart TB
    subgraph Implemented["Implemented Subsystems (main — 14 Packages)"]
        API["uvm.api (prepare_dataset, train_model, evaluate_model, compare_models, export_for_deployment, load_deployed_model, predict_deployed)"]
        API --> DATA["uvm.data & uvm.data.vision (IDX, Synthetic, Native, YOLO, COCO, VOC, Splits, Converters, Augmentations)"]
        API --> INST["uvm.instances (IMI Workspaces, Registry, Locks, Snapshots, Evaluations, ModelInstanceFactory)"]
        API --> TASKS["uvm.tasks (VisionClassificationTask, VisionFCOSDetectionTask)"]
        API --> EVAL["uvm.evaluation (evaluate_classifier, T4 diagnostics & comparisons)"]
        API --> EXP["uvm.export (.pt, safetensors, atomic bundles, ONNX + ORT parity gate)"]
        API --> INF["uvm.inference (DeployedPredictor — isolated from training/data/instances)"]

        INST --> TRAIN["uvm.training (SGD, Adam, AdamW, Schedulers, Callbacks, Trainer, v1-v3 Checkpoints)"]
        INST --> ARCH["uvm.architectures (UVMMnistCNN, UVMBackbone, UVMPANNeck, UVMClassifier, UVMFCOSDetector)"]
        TASKS --> VISION["uvm.vision (VisionInputSpec, VisionImage, BoundingBoxes, DetectionAnnotation, Metrics)"]
        TASKS --> ARCH
        EXP --> ARCH
        INF --> EXP
        INF --> ARCH
        INF --> VISION
        GEOM["uvm.geometry (Core primitives, Calibration, Edges, Fitting, Measurement, Vision Bridge)"] --> VISION

        ARCH --> LAYERS["uvm.layers (Linear, Conv2d, Norm, Blocks, Shape, Losses, init)"]
        LAYERS --> OPS["uvm.ops (linear, conv2d, activations, norm, pool, shape, losses, boxes, fcos, nms)"]
        OPS --> CORE["uvm.core (UVMModule, UVMParameter, device, seed, contracts, sampling, schema, specs, exceptions)"]
    end

    subgraph Planned["Planned / Not Yet Implemented"]
        VTASKS["Additional uvm.tasks (Counting, Semantic/Instance Segmentation, Keypoints, Tracking, Anomaly, Regression)"]
        PLAT["uvm.platform (UVM Studio v0.1)"]
        AUTO["uvm.tensor & uvm.autograd (Future Independent Tensor/Autograd Engines)"]
    end
```

---

## 2. Subsystem Responsibilities

### Implemented Subsystems (`main` — 14 Packages)

| Package | Responsibility | Owns | Does NOT Own |
| :--- | :--- | :--- | :--- |
| `uvm.core` | Runtime foundation | `UVMModule`, `UVMParameter`, device resolution, seeding, `contracts`, `sampling`, `schema`, `specs`, `validation`, `UVMError` hierarchy | Neural math, training loops, dataset I/O |
| `uvm.ops` | Stateless differentiable math | `linear`, `conv2d`, `relu`/`leaky_relu`/`silu`/`gelu`/`sigmoid`, `batch_norm2d`, `layer_norm`, `max_pool2d`, `adaptive_avg_pool2d`, `flatten`, `upsample_nearest2d`, losses, `boxes`, `fcos`, `nms` | Parameter storage, state mutation, optimizers |
| `uvm.layers` | Stateful network modules & init | `Linear`, `Conv2d`, activations, norms, `ResidualBlock`, `ConvBNAct`, `SPPContext`, pooling, shape, `Sequential`, `CrossEntropyLoss`, `init.*` | Training loop, optimizer state, dataset loading |
| `uvm.architectures` | Model compositions | `UVMMnistCNN`, `UVMBackbone`, `UVMPANNeck`, `UVMClassifier`, `UVMFCOSDetector` | Loss computation, optimization, file serialization |
| `uvm.vision` | Vision data & metric contracts | `VisionInputSpec`, `VisionImage`, `VisionImageBatch`, `BoundingBoxes`, `DetectionAnnotation`, adapter protocols, classification & detection metrics | File I/O, dataset adapters, task training loops |
| `uvm.data` | Dataset pipelines | MNIST IDX, synthetic digits, generic `splits`/`transforms`, and `uvm.data.vision` (Native/YOLO/COCO/VOC/ImageFolder, EXIF transforms, collation, `converters`, `augmentations`, `splits`) | Model forward pass, training loops, UI |
| `uvm.tasks` | Task runtimes | `VisionClassificationTask`, `VisionFCOSDetectionTask`, prediction & schema contracts | Dataset parsing, workspace locking |
| `uvm.geometry` | Classical geometry & metrology | Primitives, calibration (`Scale`, `Camera`, `PlanePose`, `Planar`), edges, fitting, measurement, propagated uncertainty, tolerance, `vision_bridge` | Neural network training |
| `uvm.training` & `uvm.instances` | Training & IMI lifecycle | `SGD`, `Adam`, `AdamW`, schedulers, clipping, callbacks, `Trainer`, `v1/v2/v3` checkpoints, workspaces, registry, locks, snapshots, `ModelInstanceFactory` | Dataset format parsing, ONNX export |
| `uvm.evaluation` | Evaluation & diagnostics | `evaluate_classifier`, `analyze_evaluation`, `compare_evaluations`, `MetricSpec` | Weight updates, gradient computation |
| `uvm.export` & `uvm.inference` | Deployment & standalone inference | Portable `.pt`/optional `safetensors`, atomic bundles, ONNX export + parity gate (`uvm.export.onnx`), `DeployedPredictor` (isolated from training/data/instances) | Training loops, workspace mutations |
| `uvm.api` | High-level unified SDK | `prepare_dataset`, `train_model`, `evaluate_model`, `compare_models`, `export_for_deployment`, `load_deployed_model`, `predict_deployed` | Low-level math kernels |

### Reserved / Unimplemented Areas

- `uvm/platform/` — **UVM Studio v0.1** (FastAPI backend & web UI, `Not Started`).
- Unimplemented Vision tasks — Object counting, semantic/instance segmentation, keypoint detection, object tracking, anomaly detection, standalone regression.
- `uvm/tensor` & `uvm/autograd` — Future independent tensor & autograd engines.

---

## 3. UVM vs. PyTorch Engine Boundary

| Component | UVM Implementation | PyTorch Infrastructure Usage |
| :--- | :--- | :--- |
| Module & Parameter Tree | `UVMModule`, `UVMParameter`, buffer tracking, `state_dict` | Not subclassed (`torch.nn.Module` / `Parameter` rejected outside `uvm.export.onnx`) |
| Linear & Conv2d | `uvm.ops.linear` (`matmul`), `uvm.ops.conv2d` (`Tensor.unfold` + grouped `matmul`) | Tensor storage & CPU/CUDA kernels (`torch.nn.Conv2d` / `Linear` not used) |
| Pooling, Norm, Activations & Vision Ops | `uvm.ops.*` (`max_pool2d`, `adaptive_avg_pool2d`, `upsample_nearest2d`, `batch_norm2d`, `layer_norm`, `fcos`, `boxes`, `nms`) | Tensor elementwise/reduction ops (`torch.nn.*` not used in native forward/backward) |
| Losses, Optimizers & Schedulers | `cross_entropy_loss`, `sigmoid_focal_loss`, `giou_loss`, `Optimizer`, `SGD`, `Adam`, `AdamW`, `LRScheduler` / `WarmupLRScheduler` | `torch.optim` and `torch.nn` losses/schedulers not used |
| Gradients | Parameter tracking, `zero_grad`, clipping, accumulation, finite checks | `torch.autograd` graph & `.backward()` (`torch.no_grad()` in eval/inference) |
| Data, Serialization & ONNX Export | `DeterministicEpochSampler`, `DeterministicBatchLoader`, atomic checkpoints & `.pt`/bundle contracts | `torch.utils.data.DataLoader`, `torch.save`/`torch.load(..., weights_only=True)`, and `torch.nn.Module`/`F` strictly isolated inside `uvm.export.onnx` for TorchScript ONNX tracing |

---

## 4. Long-Term Independent Engine Evolution

See [ENGINE_EVOLUTION_ROADMAP.md](ENGINE_EVOLUTION_ROADMAP.md) for the complete 8-engine architecture blueprint (Tensor, Autograd, Computational Graph, Neural Execution, Optimization, Training, Architecture, and Deployment engines). None of the custom `uvm.tensor` or `uvm.autograd` engines are currently implemented.

---

## 5. Vision Capability Status

| Capability | Status | Notes |
| :--- | :--- | :--- |
| Image Classification | **Implemented and tested** | `UVMClassifier`, `UVMMnistCNN`, `VisionClassificationTask`, full dataset/export/inference lifecycle. |
| Object Detection | **Implemented and tested** | `UVMFCOSDetector`, `VisionFCOSDetectionTask`, FCOS ops/losses/NMS, COCO/VOC/YOLO/Native, export/inference. |
| Geometric Measurement | **Implemented and tested** | `uvm.geometry`: calibration, edge extraction, line/circle/ellipse fitting, propagated uncertainty, tolerance, Vision bridge. |
| Counting, Instance Seg, Semantic Seg, Keypoints, Tracking, Anomaly, Regression | **Missing** | Reusable backbone/neck/upsample/detection primitives exist, but no dedicated task heads, losses, metrics, or dataset contracts are implemented. |

---

## 6. Technical Debt & Known Limitations Register

- **CUDA verification gap:** `134` `@pytest.mark.cuda` tests skip on CPU-only hosts; physical CUDA validation is completed for `Core v0.2` only and pending for `Backbone`, `Vision`, `Geometry`, `Trainer`, and `Deploy`.
- **ONNX export concurrency & scope:** `export_onnx_model()` is CPU `float32` only and uses scoped `_onnx_export_op_shims()` on `uvm.layers.conv.conv2d` / `uvm.layers.pooling.max_pool2d` (not thread-safe with concurrent native forward passes).
- **Incomplete preprocessing replay:** `preprocessing_config.json` records `VisionInputSpec` only, not training-time `resize_mode="letterbox"` or Pillow resampling.
- **Inference test coverage gaps:** `DeployedPredictor` lacks unit tests for the `safetensors` runtime path and multi-batch (`N > 1`) FCOS inference.
- **Windows symlink tests:** `2` filesystem-security tests skip when Windows symlink privilege is unavailable.

