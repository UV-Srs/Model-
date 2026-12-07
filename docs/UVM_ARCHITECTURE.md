# UVM (Universal Vision Model) — System Architecture

**Document Status:** Updated for `UVM Core v0.2` (`v0.2.0` on `main` — CPU & Tesla T4 Validated at `f505324`)  
**Project:** UVM — Universal Vision Model Ecosystem  
**Target Runtime:** Python 3.11+ / PyTorch Tensor & Autograd Backend (CPU and compatible CUDA)

---

## 1. Executive Summary & Long-Term Vision

UVM (Universal Vision Model) is an independently engineered, modular AI model architecture ecosystem. While its initial milestones (**UVM Core v0.1** through **UVM Studio v0.1**) focus on **computer vision**, the core abstractions—parameter management, stateless tensor operations, stateful modules, optimization, dataset validation, training orchestration, evaluation, independent model serialization, and export—are designed from day one to scale cleanly into **natural language processing, audio processing, and additional modalities** in **UVM Multimodal v0.1** without forcing computer-vision assumptions onto unrelated domains.

### End-State User Journey
The complete UVM platform is designed around a deterministic, auditable 10-step workflow:
1. **Select or describe an AI task** (classification, detection, segmentation, counting, anomaly detection, keypoints, geometric measurement, tracking).
2. **Upload or register a dataset**.
3. **Validate and inspect the dataset structure** (strict schema and annotation validation; zero silent acceptance of corrupt data).
4. **Select and configure a UVM architecture** (built exclusively from UVM's own layer implementations and random initialization).
5. **Configure training** (optimizer, learning rate schedule, gradient clipping, seed, device, callbacks).
6. **Train a model** with live metrics, history tracking, and safe checkpointing.
7. **Evaluate performance** on held-out validation/test splits with task-appropriate metrics.
8. **Save an independent trained model** under a unique `model_id` with isolated artifacts.
9. **Export the model** (native checkpoint + verified ONNX where supported, plus preprocessing and label metadata).
10. **Download and run inference externally** outside UVM using self-contained artifacts and inference instructions.

---

## 2. Non-Negotiable Architectural Decisions

### 2.1 Zero Pretrained Models or Weights
- Every architecture in UVM is designed and composed from UVM's own layer abstractions.
- **Forbidden:** importing or wrapping pretrained architectures (`torchvision.models`, `timm`, `ultralytics`, `segmentation_models_pytorch`, `transformers` model weights) or downloading external weights.
- All models start exclusively from **random initialization** implemented in `uvm.layers.init`.

### 2.2 UVM vs. PyTorch Responsibility Boundary (Explicit Transparency)
UVM builds its own neural network engine on top of PyTorch's tensor memory model, hardware kernels, and (initially) automatic differentiation. The table below defines the exact boundary between UVM-owned logic and PyTorch-provided primitives:

| Capability | Provided by UVM | Provided by PyTorch (Initial Milestones) | Future UVM Evolution |
| :--- | :--- | :--- | :--- |
| **Tensor Storage & Hardware Dispatch** | Device selection (`resolve_device`), dtype/shape validation | `torch.Tensor` memory layout, CPU/CUDA dispatch | Keep PyTorch tensor kernels or custom C++/CUDA ops where needed |
| **Automatic Differentiation** | Parameter `requires_grad` tracking, explicit `zero_grad()`, grad clipping | `torch.autograd` graph construction & `.backward()` | Dedicated custom autograd engine (`uvm.autograd`) behind `uvm.ops` |
| **Primitive Math Kernels** | Numerical stability wrappers (e.g., log-sum-exp, epsilon guards), shape checks | Low-level tensor ops (`torch.matmul`, `torch.conv2d` / `F.conv2d`, elementwise ops) | Optional custom kernels while preserving `uvm.ops` signatures |
| **Module & Parameter Abstractions** | `UVMModule`, `UVMParameter`, buffer registration, `train()`/`eval()`, `state_dict()` | None (`torch.nn.Module` is **not** subclassed) | Native UVM module tree |
| **Initialization** | Custom `kaiming_uniform_`, `xavier_uniform_`, `zeros_`, `ones_`, `normal_` | `torch.empty`, RNG generators (`torch.Generator`) | Same |
| **Layers & Architectures** | `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `BatchNorm2d`, `LayerNorm`, `ResidualBlock`, custom CNN backbones, task heads | None (`torch.nn.*` layer classes are **not** used) | Expanded layer & modality families |
| **Losses & Optimizers** | `CrossEntropyLoss`, task-specific losses, `SGD` (momentum), `Adam` (bias-corrected moments), LR schedulers | None (`torch.optim.*` is **not** used) | Expanded optimizers & schedulers |
| **Training, Eval, Data, Export** | Loops, callbacks, history, strict dataset validators, metrics, independent model bundles, ONNX parity verifier | `torch.save`/`load` (or `safetensors`), `torch.onnx.export` | Platform & multi-modality pipelines |

> **Architectural Rule (Custom Autograd Replacement Interface):** Separating stateless tensor math (`uvm.ops`) from stateful layers (`uvm.layers`) and module/parameter management (`uvm.core`) defines a clean replacement seam for UVM's future custom autograd engine (`uvm.autograd`):
> 1. **Layer/Architecture Isolation:** `uvm.layers`, `uvm.architectures`, and `uvm.tasks` invoke only `uvm.ops.*` functions and store weights only in `UVMParameter`—never calling `torch.autograd.Function` directly.
> 2. **Parameter & Gradient Contract:** `UVMParameter` exposes `.data`, `.grad`, `.requires_grad`, and `.zero_grad()`, while `uvm.training` calls explicit `backward_step(loss)` / `optimizer.step()` hooks rather than hardcoding PyTorch-specific graph internals.
> 3. **Backend Swap Boundary:** Introducing `uvm.autograd` later only requires switching `uvm.ops` dispatch and `UVMParameter` backing nodes without altering layer, backbone, task, or training APIs.

### 2.3 Development Priority Hierarchy
When architectural trade-offs arise, decisions follow this strict priority order:
1. **Mathematical correctness** (verified via finite-difference gradchecks and analytical reference tests)
2. **Architecture quality** (clean separation of concerns, strict DAG dependencies, zero bloat)
3. **Training stability** (finite checks, numerical guards, normalization, gradient clipping)
4. **Accuracy** (validated scientifically on held-out test splits)
5. **Memory efficiency** (avoiding unnecessary tensor copies/retention)
6. **Inference speed** (only after items 1–5 are verified)

---

## 3. System Modularity & Dependency Graph

UVM is structured as a strict **Directed Acyclic Graph (DAG)** of packages. Lower layers must never import from higher layers.

```mermaid
flowchart TD
    API["uvm.api / uvm.platform"] --> TRAIN["uvm.training"]
    API --> EVAL["uvm.evaluation"]
    API --> INFER["uvm.inference"]
    API --> EXPORT["uvm.export"]
    API --> DATA["uvm.data"]

    TRAIN --> ARCH["uvm.architectures"]
    TRAIN --> TASKS["uvm.tasks"]
    EVAL --> TASKS
    EVAL --> DATA
    INFER --> ARCH
    INFER --> TASKS
    INFER --> DATA
    EXPORT --> ARCH
    EXPORT --> TASKS

    TASKS --> LAYERS["uvm.layers"]
    TASKS --> GEOM["uvm.geometry"]
    ARCH --> LAYERS
    ARCH --> CORE["uvm.core"]

    LAYERS --> OPS["uvm.ops"]
    LAYERS --> CORE
    OPS --> CORE
    GEOM --> CORE
    DATA --> CORE
```

### Module Responsibilities & Target Milestones

1. **`uvm/core/` — Foundation Engine (`UVM Core v0.1`, expanded in `UVM Core v0.2`)**
   - `UVMModule`: Hierarchical module container supporting named parameters, buffers, child modules, `train(mode)`, `eval()`, `parameters()`, `named_parameters()`, `to(device)`, `state_dict()`, and `load_state_dict()`.
   - `UVMParameter`: Wrapper around `torch.Tensor` with explicit `requires_grad=True`, name/shape metadata, and `grad` accessors.
   - `device.py`: `resolve_device()`, CUDA availability detection, explicit CPU fallback, tensor/module device transfer validation.
   - `reproducibility.py`: Deterministic seed setting (`random`, `numpy`, `torch`, optional deterministic algorithms), RNG state snapshot/restore (`get_rng_state`, `set_rng_state`), isolated `torch.Generator` & epoch data-order shuffling (`deterministic_shuffle_indices`), experiment config normalization/hashing, and `capture_reproducibility_metadata`.
   - `exceptions.py`: Explicit exception hierarchy (`UVMError`, `UVMConfigError`, `UVMShapeError`, `UVMDataValidationError`, `UVMCheckpointError`, `UVMExportError`, `UVMDeviceError`, `UVMNumericalError`).
   - `identity.py`: Unique `model_id` and `run_id` generators.

2. **`uvm/ops/` — Stateless Differentiable Operations (`UVM Core v0.1`+)**
   - Pure functional tensor operations: `linear`, `conv2d`, `relu`, `leaky_relu`, `silu`, `gelu`, `max_pool2d`, `flatten`, `batch_norm2d`, `layer_norm`, `log_softmax`, `cross_entropy_loss`.
   - Enforces explicit shape, dtype, and rank validation before executing PyTorch tensor kernels.
   - Serves as the future integration boundary for UVM's custom autograd engine.

3. **`uvm/layers/` — Stateful Neural Network Building Blocks (`UVM Core v0.1`, `UVM Core v0.2`)**
   - `init.py`: Parameter initialization algorithms (`calculate_fan_in_and_fan_out`, `kaiming_uniform_`, `kaiming_normal_`, `xavier_uniform_`, `xavier_normal_`, `zeros_`, `ones_`, `uniform_`, `normal_`).
   - `linear.py`: `Linear(in_features, out_features, bias=True)`.
   - `conv.py`: `Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True)`.
   - `activations.py`: `ReLU`, `LeakyReLU`, `SiLU`, `GELU`, and `build_activation`.
   - `pooling.py` & `shape.py`: `MaxPool2d`, `Flatten`.
   - `normalization.py`: `BatchNorm2d`, `LayerNorm` (**UVM Core v0.2**).
   - `blocks.py`: `ResidualBlock` with identity/projection shortcuts (**UVM Core v0.2**).
   - `containers.py`: `Sequential`.

4. **`uvm/architectures/` — Custom UVM Backbones & Models (`UVM Core v0.1`, `UVM Backbone v0.1`, `UVM Multimodal v0.1`)**
   - **UVM Core v0.1:** `UVMMnistCNN` — compact, deterministic custom CNN baseline for MNIST validation.
   - **UVM Backbone v0.1:** `UVMBackbone` — original UVM configurable multi-scale residual CNN backbone supporting configurable stage depths, channel widths, downsampling strides, feature pyramid/fusion outputs, input shape validation, and parameter/MAC complexity reporting.
   - **UVM Multimodal v0.1:** Separate subpackages (`uvm/architectures/vision/`, `uvm/architectures/nlp/`, `uvm/architectures/audio/`).

5. **`uvm/geometry/` — Geometric & Calibrated Measurement Engine (`UVM Geometry v0.1`)**
   - Bounding box representations and transforms (`xyxy`, `xywh`, `cxcywh`, IoU, GIoU, NMS).
   - Keypoint coordinate transforms & heatmap decoding.
   - Camera / scale calibration models (pixel-to-physical unit scale factors, homography / perspective planar rectification, uncertainty propagation) combined with learned geometry predictions for the Geometric Measurement task.

6. **`uvm/tasks/` — Distinct Computer Vision Task Modules (`UVM Vision v0.1`, `UVM Geometry v0.1`)**
   Each task defines its own schema, model head, loss function, postprocessor, label contract, and evaluation metric bindings:
   - `classification`: Single/multi-label logits head, Cross-Entropy, Top-k accuracy, confusion matrix, per-class F1.
   - `detection`: Multi-scale detection head, box regression + classification/objectness losses, NMS, mAP@IoU.
   - `semantic_segmentation`: Dense pixel decoder head, pixel cross-entropy / Dice loss, mIoU, per-class IoU.
   - `instance_segmentation`: Box/mask head, mask loss + box/class losses, mask mAP.
   - `counting`: Density map / regression head, L1/MSE + count consistency loss, MAE, RMSE, MAPE.
   - `anomaly_detection`: Reconstruction / feature-distance / one-class scoring head, AUROC, AUPRC, F1@threshold.
   - `keypoint_detection`: Heatmap / coordinate regression head, MSE/Wing loss, OKS / PCK.
   - `tracking`: Neural detection/embedding head + algorithmic association tracker (Kalman filter + Hungarian/IoU matching), MOTA/IDF1/ID-switch metrics.
   - `measurement` (**UVM Geometry v0.1**): Learned landmark/edge geometry head + `uvm.geometry` calibrated physical measurement engine, MAE/relative error in physical units.

7. **`uvm/data/` — Universal Dataset, Validation & Preprocessing (`UVM Core v0.1` minimal -> `UVM Trainer v0.1` full)**
   - Strict dataset & annotation validators (bounds checking, NaN/Inf rejection, missing label/image detection, class index integrity).
   - Explicit dataset format adapters/converters (ImageFolder, COCO JSON, YOLO TXT, Pascal VOC XML, Mask PNGs, CSV/JSON tabular keypoints & measurements) converted into canonical UVM dataset manifests.
   - Deterministic stratified/random train/val/test splitting, preprocessing pipelines, geometry-consistent augmentations (updating boxes/masks/keypoints together), and batch loaders.

8. **`uvm/training/` — Optimization, Loops, Callbacks & Checkpointing (`UVM Core v0.1`, `UVM Core v0.2`, `UVM Trainer v0.1`)**
   - `optimizers.py`: Custom `Optimizer` base class (`get_lr`/`set_lr`), `SGD` (with momentum, weight decay), `Adam` (with bias-corrected $\hat{m}_t, \hat{v}_t$, weight decay, numerical $\epsilon$).
   - `schedulers.py` (**UVM Core v0.2**): `LRScheduler`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`.
   - `clipping.py` (**UVM Core v0.2**): `clip_grad_norm_` (`GradNormStats`), `clip_grad_value_` (`GradValueStats`).
   - `history.py` (**UVM Core v0.2**): `EpochMetrics`, `TrainingHistory` with structured JSON persistence.
   - `callbacks.py` (**UVM Core v0.2**): `Callback`, `CallbackList`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateMonitor`, `ProgressLogger`.
   - `trainer.py`: Explicit training & validation loop with finite-value guards, gradient clipping hooks, scheduler stepping (`epoch` or `batch`), callback lifecycle hooks, and `TrainingHistory`.
   - `checkpoint.py`: Backward-compatible (`v1` & `v2`) atomic checkpoint saving/loading preserving model weights, optimizer state, scheduler state, history, RNG state, reproducibility metadata, and config hashes.

9. **`uvm/evaluation/` — Scientific Validation & Metrics (`UVM Core v0.1` -> `UVM Trainer v0.1`)**
   - Held-out evaluation runner (never uses training accuracy alone).
   - Task-specific metric calculators, per-class breakdowns, calibration/overfitting gap diagnostics (train vs. val/test delta), and structured `EvaluationReport`.

10. **`uvm/inference/` — Standalone Prediction Runtime (`UVM Deploy v0.1`)**
    - Loads an independent model bundle, validates input tensors/images against `preprocessing_config.json`, applies exact deterministic preprocessing, runs forward pass under `no_grad` in `eval()` mode, and decodes outputs with `labels.json`.

11. **`uvm/export/` — Independent Model Packaging & ONNX Verification (`UVM Deploy v0.1`)**
    - Packages self-contained model bundles under `trained_models/<model_id>/`.
    - Exports native PyTorch/safetensors checkpoints and ONNX graphs.
    - **Mandatory Parity Check:** Runs ONNX Runtime on deterministic test inputs and asserts numerical equivalence (`atol`/`rtol`) against native UVM forward outputs before marking export valid.

12. **`uvm/api/` — Unified Programmatic Interface (`UVM Trainer v0.1`, `UVM Deploy v0.1`)**
    - High-level, strongly typed facade (`create_model`, `load_dataset`, `train`, `evaluate`, `predict`, `save_model`, `load_model`, `export_model`) backed by validated task configuration schemas.

---

## 4. Model Independence Architecture

Every training run produces an isolated, immutable model directory under `trained_models/<model_id>/`:

```text
trained_models/
└── uvm_cls_mnist_cnn_20261203_181500_a1b2c3d4/
    ├── model_config.json          # Model ID, task type, created_at, UVM version
    ├── architecture_config.json   # Exact architecture name & hyperparameters
    ├── preprocessing_config.json  # Input size, channel order, normalization mean/std
    ├── labels.json                # Class index <-> label name mapping / task schema
    ├── training_metadata.json     # Optimizer, LR, epochs, seed, device, git SHA
    ├── evaluation_metrics.json    # Held-out test & validation metrics + class breakdown
    ├── checkpoints/
    │   ├── best.pt                # Atomic checkpoint (weights + metadata + schema version)
    │   └── last.pt
    └── export/                    # Generated in UVM Deploy v0.1
        ├── model.onnx
        ├── export_report.json     # Native vs ONNX max abs/rel diff verification
        └── INFERENCE.md           # Self-contained usage instructions
```

**Guarantees:**
- Unique `model_id` prevents any training run from overwriting another model's weights, configs, or metrics.
- Checkpoint files include a `format_version`, `model_id`, and `architecture_config` hash so loading mismatched weights into an incompatible model raises `UVMCheckpointError` immediately.
- Writes use a temporary file + atomic replace (`os.replace`) so interrupted runs do not corrupt saved artifacts.

---

## 5. Future Expansion Design (`UVM Studio v0.1` & `UVM Multimodal v0.1`)

- **`UVM Studio v0.1` (Private Platform):** A thin FastAPI service + web UI layer (`uvm/platform/`) consumes `uvm.api` via asynchronous job queues. All ML logic remains in `uvm.*`, ensuring CLI, Python SDK, and web platform share identical execution paths.
- **`UVM Multimodal v0.1` (NLP, Audio & Other Modalities):**
  - `uvm.core`, `uvm.ops`, `uvm.training`, `uvm.evaluation`, and `uvm.export` remain modality-agnostic.
  - Computer vision models/tasks namespace cleanly (`uvm.architectures.vision`, `uvm.tasks.vision`), while non-CV modalities introduce dedicated pipelines:
    - **NLP:** `uvm.data.text` (tokenizers, vocabularies, sequence batching), `uvm.layers.sequence` (embeddings, attention, positional encoding), `uvm.architectures.nlp`, `uvm.tasks.nlp`.
    - **Audio:** `uvm.data.audio` (waveform loading, STFT/mel-spectrogram transforms), `uvm.layers.spectral` (1D convs, temporal blocks), `uvm.architectures.audio`, `uvm.tasks.audio`.

---

## 6. Architectural Risks, Compatibility Considerations & Missing Components

### 6.1 Key Architectural Risks & Mitigations

| Risk Area | Description | Mitigation |
| :--- | :--- | :--- |
| **Autograd Transition Seam** | Tightly coupling layers to `torch.autograd` internals would make introducing UVM's future custom autograd engine costly. | Keep stateless math inside `uvm.ops` and parameter/grad ownership inside `UVMParameter` / `UVMModule`, isolating autograd execution behind a narrow interface. |
| **Train vs. Eval State Divergence & ONNX Export** | Custom `BatchNorm2d`, `Dropout`, or dynamic control-flow heads can behave differently between `train()`, `eval()`, and ONNX Runtime. | Enforce explicit `mode` flags in `UVMModule`, deterministic `eval()` paths, and mandatory `onnxruntime` numerical parity checks in **UVM Deploy v0.1**. |
| **Multi-Task Label & Augmentation Drift** | Spatial augmentations (resize, crop, flip) can silently desynchronize bounding boxes, masks, and keypoints from images. | Centralize coupled sample transforms in `uvm.data` (**UVM Trainer v0.1**) with strict coordinate round-trip and boundary validation tests. |
| **Geometric Calibration Error Propagation** | Combining neural landmark predictions with planar homography or pixel-to-unit scale factors can amplify small pixel errors into large physical errors. | Implement analytical uncertainty checks and synthetic ground-truth calibration targets in `uvm.geometry` (**UVM Geometry v0.1**). |
| **Hardware & Dependency Skew (CPU vs. CUDA)** | Current host runs `torch 2.15.0+cpu` without `nvidia-smi` on PATH; CUDA kernels and mixed-precision behavior cannot be executed on CPU-only hardware. | Enforce `resolve_device()`, separate CPU/CUDA install guides, and explicit `@pytest.mark.cuda` test markers that never fake CUDA passes. |
| **Silent Checkpoint / Config Drift** | Loading weights after refactoring a layer or architecture can silently misbind tensors or produce degraded predictions. | Store `format_version`, `model_id`, and an `architecture_config` hash inside every checkpoint and validate strictly on load. |

### 6.2 Intentionally Missing Components (Deferred by Milestone Plan)
At the **UVM Foundation** milestone, all runtime modules (`uvm/core` through `uvm/api`, `pyproject.toml`, `.gitignore`, tests, and examples) are intentionally unimplemented until **UVM Core v0.1** and subsequent milestones are approved.

