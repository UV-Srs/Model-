# UVM — Development Roadmap

**Document Status:** `UVM Core v0.1` through `UVM Deploy v0.1` Merged on `main` (PR #15 `cf6f69b`); `UVM Studio v0.1` Not Started
**Versioning Policy:** Development goals are tracked by named **Milestones**. Shipped software releases follow **Semantic Versioning** (`v0.1.0`, `v0.2.0`, `v1.0.0`, etc.). Milestone names describe development goals; release versions describe actual released software.  
**Governance Rule:** Do not begin the next milestone until the current milestone has passed its acceptance criteria and received project-owner approval.

---

## Official Milestone Sequence

| # | Milestone Name | Target Release | Completion Status |
| :-: | :--- | :--- | :--- |
| 1 | **UVM Foundation** | `v0.0.1-plan` (Docs & Repo Structure) | `Completed (Approved)` |
| 2 | **UVM Core v0.1** | `v0.1.0` | `Merged on main` |
| 3 | **UVM Core v0.2** | `v0.2.0` | `Merged & Validated on main` |
| 4 | **UVM Backbone v0.1** | `v0.3.0` | `Merged on main` |
| 5 | **UVM Vision v0.1 & v0.2** | `v0.4.0` | `Merged on main (Classification & FCOS Detection)` |
| 6 | **UVM Geometry v0.1** | `v0.5.0` | `Merged on main` |
| 7 | **UVM Trainer v0.1** | `v0.6.0` | `Merged on main` |
| 8 | **UVM Deploy v0.1** | `v0.7.0` | `Merged on main (PR #15)` |
| 9 | **UVM Studio v0.1** | `v0.8.0` | `Not Started` |
| 10 | **UVM Multimodal v0.1** | `v1.0.0` | `Not Started` |

---

## 1. UVM Foundation

- **Completion Status:** `Completed (Approved)`
- **Target Release:** Pre-release architectural baseline
- **Objectives:**
  - Inspect the workspace, Python runtime, hardware/CUDA availability, and installed dependencies.
  - Establish the non-negotiable architectural boundaries, repository layout, engineering standards, testing policy, and dependency plan before writing engine code.
- **Deliverables:**
  - `docs/UVM_ARCHITECTURE.md`
  - `docs/DEVELOPMENT_ROADMAP.md`
  - `docs/ENGINEERING_STANDARDS.md`
  - `docs/TESTING_STRATEGY.md`
  - `docs/DEPENDENCY_PLAN.md`
  - `docs/PROJECT_STRUCTURE.md`
  - `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, and initial repository directory skeleton.
- **Dependencies:** None (initial milestone).
- **Acceptance Criteria:**
  - Environment inspected and accurately documented (Python, PyTorch CPU/CUDA status, installed packages).
  - Transparent UVM vs. PyTorch responsibility boundary defined.
  - All 9 required Foundation documentation files and repository skeleton reviewed and approved by the project owner.
- **Testing Requirements:**
  - Verify workspace directory structure and environment inspection commands execute cleanly with accurate reporting.
- **Documentation Requirements:**
  - Complete architecture, roadmap, engineering standards, testing strategy, dependency plan, project structure specification, `README.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`.

---

## 2. UVM Core v0.1

- **Completion Status:** `Merged on main (Release Tag Pending)` (including auxiliary **UVM GPU Foundation** readiness)
- **Target Release:** `v0.1.0`
- **Objectives:**
  - Implement UVM's foundational neural network engine from scratch (module/parameter abstractions, random initialization, core CNN layers, cross-entropy loss, custom SGD/Adam optimizers, training/evaluation loops, safe checkpoints, and device management) validated on an initial custom MNIST CNN.
- **Deliverables:**
  - `pyproject.toml`, `.gitignore`, `.venv` setup (Python 3.11.9).
  - `uvm.core`: `UVMModule`, `UVMParameter`, buffer handling, `resolve_device()`, `set_seed()`, custom `UVMError` hierarchy, unique `model_id` generation.
  - `uvm.ops`: `linear`, `conv2d`, `relu`, `max_pool2d`, `flatten`, `log_softmax`, `cross_entropy_loss`.
  - `uvm.layers`: `init` (`kaiming_uniform_`, `xavier_uniform_`, `zeros_`, `ones_`), `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Sequential`.
  - `uvm.training`: `Optimizer` base, custom `SGD` (momentum, weight decay), custom `Adam` (bias-corrected moments), `Trainer`, `Evaluator`, atomic checkpoint save/load.
  - `uvm.architectures`: `UVMMnistCNN` (custom CNN starting from random initialization).
  - `examples/`: Reproducible MNIST CNN training/evaluation script.
- **Dependencies:** Approval of **UVM Foundation**.
- **Acceptance Criteria:**
  - All layers pass forward shape tests, `Linear` analytical verification, and `Conv2d` comparison against an independent reference implementation.
  - Gradients verified via finite differences (`torch.autograd.gradcheck` in `float64`).
  - `SGD` and `Adam` parameter updates match analytical equations within strict tolerance.
  - `NaN` and `Inf` detection catches numerical divergence and extreme logits remain finite.
  - Training loss decreases reliably on controlled synthetic learning tasks and MNIST.
  - Checkpoint save/load reproduces identical predictions and preserves model independence.
  - CPU execution passes 100% of tests; CUDA execution passes when compatible hardware is available.
- **Testing Requirements:**
  - Unit, shape, `Linear` analytical check, `Conv2d` independent reference check, `float64` finite-difference gradient, `SGD`/`Adam` numerical, `NaN`/`Inf` detection, synthetic & MNIST convergence, checkpoint equivalence, and CPU/CUDA device tests.
- **Documentation Requirements:**
  - Docstrings on all public modules, classes, and functions (including tensor shape contracts); `README.md` quickstart and `CHANGELOG.md` entry for `v0.1.0`.

---

## 3. UVM Core v0.2

- **Completion Status:** `Validated on main (v0.2.0 Release Ready)` (`f505324`)
- **Target Release:** `v0.2.0`
- **Objectives:**
  - Expand the core engine for deep-network training stability, normalization, residual connectivity, learning-rate scheduling, gradient clipping, callbacks, history tracking, and strict reproducibility controls.
- **Deliverables:**
  - `uvm.ops`: `batch_norm2d`, `layer_norm`, `leaky_relu`, `silu`, `gelu`.
  - `uvm.layers`: `BatchNorm2d` (distinct `train()` / `eval()` statistics), `LayerNorm`, `LeakyReLU`, `SiLU`, `GELU`, `ResidualBlock` (configurable identity/projection skip connection, norm, activation, stride, and residual scale).
  - `uvm.core.reproducibility`: `get_rng_state`, `set_rng_state`, `create_generator`, `deterministic_shuffle_indices`, `normalize_experiment_config`, `compute_experiment_config_hash`, `capture_reproducibility_metadata`, and explicit `REPRODUCIBILITY_LIMITATIONS`.
  - `uvm.training`: LR schedulers (`StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`), `clip_grad_norm_`, `clip_grad_value_`, `Optimizer.get_lr()` / `set_lr()`, callbacks (`EarlyStopping`, `ModelCheckpoint`, `LearningRateMonitor`, `ProgressLogger`), `TrainingHistory`, backward-compatible `v2` checkpointing, and `Trainer` integration.
- **Dependencies:** Completion and approval of **UVM Core v0.1**.
- **Acceptance Criteria:**
  - `BatchNorm2d` and `LayerNorm` match analytical normalization formulas and update running statistics only in `train()` mode.
  - `ResidualBlock` sustains stable gradient flow across multi-block stacks with zero `NaN`/`Inf`.
  - Schedulers and gradient clipping pass analytical step-by-step checks and checkpoint resume checks.
  - Repeated runs with identical seeds produce identical CPU training histories and resumed checkpoints match uninterrupted training.
  - Physical CUDA verification on Google Colab Tesla T4 passes all Core v0.2 checks before merge/tag approval.
- **Testing Requirements:**
  - Unit, `float64` `gradcheck`, `train()` vs. `eval()` mode behavior tests, gradient norm/value clipping tests, callback lifecycle tests, integration resume tests, and physical CPU/CUDA validation.
- **Documentation Requirements:**
  - Updated layer/scheduler/callback docstrings, [docs/CORE_V0_2_GUIDE.md](CORE_V0_2_GUIDE.md), updated standards/testing/roadmap/architecture docs, and `CHANGELOG.md` entry.

---

## 4. UVM Backbone v0.1

- **Completion Status:** `Merged on main` (PR #5)
- **Target Release:** `v0.3.0`
- **Objectives:**
  - Design and implement UVM's own original configurable multi-scale CNN backbone without copying pretrained architectures.
- **Deliverables:**
  - `uvm.architectures`: `UVMBackbone` featuring configurable stem, stage depths, channel widths, residual connections, multi-scale feature extraction (`S2`–`S5`-style feature pyramid outputs), feature fusion block, initialization strategy, input shape validation, and model complexity reporting (parameter count, trainable parameters, analytical MACs/FLOPs, activation estimates).
- **Dependencies:** Completion and approval of **UVM Core v0.2**.
- **Acceptance Criteria:**
  - Configurable presets build cleanly across varying channel widths, depths, and input resolutions.
  - Multi-scale feature outputs return exact expected tensor shapes and strides.
  - Complexity reporter matches analytical layer-by-layer MAC/parameter calculations.
  - Training from random initialization converges on multi-class image benchmarks.
- **Testing Requirements:**
  - Parameterized shape & stride tests, complexity calculation verification tests, gradient flow tests across all feature scales, and multi-class convergence tests.
- **Documentation Requirements:**
  - Architecture specification in `docs/` detailing UVM's original design choices, documented research inspirations, configuration options, and `CHANGELOG.md` entry for `v0.3.0`.

---

## 5. UVM Vision v0.1 & v0.2

- **Completion Status:** `Merged on main` (PR #9, PR #10, PR #11, PR #12 — Classification & FCOS Detection implemented and tested; Counting, Semantic/Instance Segmentation, Keypoints, Tracking, Anomaly, and Regression deferred)
- **Target Release:** `v0.4.0`
- **Objectives:**
  - Implement independently testable computer vision task modules—each with dedicated output heads, losses, label contracts, postprocessors, and scientific evaluation metrics—and algorithmic+neural object tracking.
- **Deliverables:**
  - `uvm.tasks` subpackages:
    1. `classification` (logits head, CE/BCE loss, Top-k accuracy, confusion matrix, per-class F1).
    2. `detection` (multi-scale box+class head, IoU/GIoU + classification/objectness loss, NMS, mAP@0.5 / mAP@0.5:0.95).
    3. `semantic_segmentation` (dense decoder head, pixel CE + Dice loss, mIoU, per-class IoU).
    4. `instance_segmentation` (box + per-instance mask head, composite loss, mask IoU & mask mAP).
    5. `counting` (density map / regression head, L1/MSE + count loss, MAE, RMSE, MAPE).
    6. `anomaly_detection` (feature-distance / reconstruction scoring head, AUROC, AUPRC, F1@threshold).
    7. `keypoint_detection` (spatial heatmap / coordinate head, MSE/Wing loss, PCK, OKS).
    8. `tracking` (neural detection/embedding head paired with algorithmic Kalman filter + Hungarian/IoU association, MOTA/IDF1/ID-switch metrics).
- **Dependencies:** Completion and approval of **UVM Backbone v0.1**.
- **Acceptance Criteria:**
  - Each task module operates independently with its own validated schema, head, loss, and metrics (no task pretends to be another).
  - Every task demonstrates decreasing loss and valid metric outputs on controlled synthetic benchmarks.
- **Testing Requirements:**
  - Per-task unit tests (head shapes, loss math, postprocessing, metric calculations), gradient checks, and per-task synthetic convergence tests.
- **Documentation Requirements:**
  - Task-by-task API & schema reference under `docs/tasks/`, metric definitions, and `CHANGELOG.md` entry for `v0.4.0`.

---

## 6. UVM Geometry v0.1

- **Completion Status:** `Merged on main` (PR #13 — Classical geometry primitives, calibration, edge extraction, shape fitting, measurement, propagated uncertainty, tolerance, and Vision bridge)
- **Target Release:** `v0.5.0`
- **Objectives:**
  - Implement UVM's geometric computation and calibrated physical measurement subsystem, combining learned geometry predictions with a calibrated mathematical measurement engine.
- **Deliverables:**
  - `uvm.geometry`: Bounding box coordinate transforms (`xyxy`, `xywh`, `cxcywh`, IoU, GIoU), keypoint coordinate transforms, planar homography & perspective rectification, pixel-to-physical scale calibration, and uncertainty/error propagation utilities.
  - `uvm.tasks.measurement`: Geometric Measurement task combining learned landmark/edge/contour geometry heads with `uvm.geometry` calibration to output physical measurements (length, area, angle, distance) and physical-unit evaluation metrics (MAE, RMSE, relative percentage error).
- **Dependencies:** Completion and approval of **UVM Vision v0.1**.
- **Acceptance Criteria:**
  - Calibration transforms and planar homography recover known physical dimensions on synthetic reference targets within strict numerical tolerance.
  - End-to-end Geometric Measurement pipeline trains learned geometry predictions and evaluates accurately in calibrated physical units.
- **Testing Requirements:**
  - Analytical geometry tests (homography, coordinate round-trips, scale factor precision), invalid calibration error tests, gradient tests on differentiable geometry layers, and measurement convergence tests.
- **Documentation Requirements:**
  - Calibration & measurement math specification in `docs/`, examples, and `CHANGELOG.md` entry for `v0.5.0`.

---

## 7. UVM Trainer v0.1

- **Completion Status:** `Merged on main` (PR #14 — Generic dataset splits, Vision format converters, deterministic augmentations, T4 evaluation diagnostics, and unified `uvm.api`)
- **Target Release:** `v0.6.0`
- **Objectives:**
  - Deliver the universal dataset validation, conversion, preprocessing, augmentation, training, evaluation, and unified high-level task API subsystem.
- **Deliverables:**
  - `uvm.data`: Strict dataset and annotation validators (fail-loud `UVMDataValidationError` on corrupt/missing/out-of-bounds annotations), explicit format converters (ImageFolder, COCO JSON, YOLO TXT, Pascal VOC XML, mask PNGs, CSV/JSON keypoints & measurements), deterministic stratified/group splits, preprocessing pipelines, geometry-consistent augmentations (updating boxes, masks, and keypoints together), and batch loaders.
  - `uvm.evaluation`: Scientific held-out evaluation runner, per-class metrics, overfitting gap diagnostics, and experiment comparison records.
  - `uvm.api` (Training/Data/Eval API): Consistent, documented task configuration schemas and unified API entry points for dataset loading, validation, model creation, training, and evaluation.
- **Dependencies:** Completion and approval of **UVM Geometry v0.1**.
- **Acceptance Criteria:**
  - Corrupt or inconsistent annotations are always rejected with actionable errors—never silently accepted.
  - Augmentations maintain exact spatial alignment across images, bounding boxes, segmentation masks, and keypoints.
  - All CV tasks can be configured, validated, trained, and evaluated through the unified `uvm.api` and documented configs.
  - Every training run writes isolated artifacts to a unique `trained_models/<model_id>/` directory without overwriting prior models.
- **Testing Requirements:**
  - Negative validation tests for every supported dataset format, geometric augmentation alignment tests, config schema validation tests, model-independence tests, and multi-task integration tests.
- **Documentation Requirements:**
  - Dataset format & validation specification, documented task config schemas under `configs/` and `docs/`, and `CHANGELOG.md` entry for `v0.6.0`.

---

## 8. UVM Deploy v0.1

- **Completion Status:** `Merged on main` (PR #15 — Portable `.pt`/optional `safetensors` weights, atomic deployment bundles, ONNX export with mandatory `onnxruntime` parity gate, standalone `DeployedPredictor`, and `uvm.api.deployment`)
- **Target Release:** `v0.7.0`
- **Objectives:**
  - Deliver independent model packaging, standalone inference, native & ONNX export, and mandatory export parity validation for using trained models outside UVM.
- **Deliverables:**
  - `uvm.inference`: Standalone inference engine replaying `preprocessing_config.json` and decoding outputs via `labels.json`.
  - `uvm.export`: Self-contained `trained_models/<model_id>/` bundle generator (`model_config.json`, `architecture_config.json`, `preprocessing_config.json`, `labels.json`, `training_metadata.json`, `evaluation_metrics.json`, native checkpoint/`safetensors`, ONNX export where supported, `export_report.json`, and generated `INFERENCE.md`).
  - `uvm.api` (Predict/Save/Load/Export API): Complete unified API lifecycle from creation through export and standalone external execution.
- **Dependencies:** Completion and approval of **UVM Trainer v0.1**.
- **Acceptance Criteria:**
  - Every exported ONNX model is automatically executed with `onnxruntime` and verified against native UVM `eval()` outputs within strict `atol`/`rtol` bounds before export succeeds.
  - Exported bundles run inference cleanly in an isolated script without importing training/dataset pipelines.
- **Testing Requirements:**
  - ONNX vs. native numerical parity tests across supported layers/tasks, bundle completeness tests, corrupted-bundle rejection tests, and standalone external inference integration tests.
- **Documentation Requirements:**
  - Export & deployment guide in `docs/`, generated per-model `INFERENCE.md` template validation, and `CHANGELOG.md` entry for `v0.7.0`.

---

## 9. UVM Studio v0.1

- **Completion Status:** `Not Started`
- **Target Release:** `v0.8.0`
- **Objectives:**
  - Build the private UVM web platform exposing the complete 10-step user journey on top of `uvm.api` without duplicating ML logic.
- **Deliverables:**
  - `uvm.platform` (FastAPI backend + job manager + web dashboard):
    - Dataset upload and validation inspection UI.
    - Task selection, architecture & training configuration UI.
    - Background job queue, live training logs, and metric curves.
    - Evaluation dashboard with held-out & class-wise results.
    - Independent model registry browser and artifact/ONNX bundle downloads.
    - Tenant/user-isolation boundaries prepared for future multi-user support.
- **Dependencies:** Completion and approval of **UVM Deploy v0.1**.
- **Acceptance Criteria:**
  - Full 10-step end-to-end journey runs through the platform against `uvm.api`.
  - Concurrent/sequential training jobs never overwrite each other's model artifacts.
  - Platform startup and API contracts pass automated integration tests.
- **Testing Requirements:**
  - FastAPI endpoint contract tests, job lifecycle & error-handling tests, upload validation tests, and end-to-end UI/API smoke tests.
- **Documentation Requirements:**
  - Platform deployment & operator guide in `docs/` and `CHANGELOG.md` entry for `v0.8.0`.

---

## 10. UVM Multimodal v0.1

- **Completion Status:** `Not Started`
- **Target Release:** `v1.0.0`
- **Objectives:**
  - Extend the UVM ecosystem beyond computer vision into NLP, audio, and additional AI modalities using dedicated architecture families, tokenizers/signal pipelines, and modality-appropriate tasks while reusing `uvm.core`, `uvm.training`, `uvm.evaluation`, and `uvm.export`.
- **Deliverables:**
  - **NLP Family:** `uvm.data.text` (tokenizers, vocabularies, sequence batching), `uvm.layers.sequence` (embeddings, positional encoding, attention blocks), `uvm.architectures.nlp`, `uvm.tasks.nlp`.
  - **Audio Family:** `uvm.data.audio` (waveform loading, STFT/mel-spectrogram transforms), `uvm.layers.spectral` (1D convs, temporal blocks), `uvm.architectures.audio`, `uvm.tasks.audio`.
  - Modality registry & isolation boundaries ensuring CV architectures are never forced onto unrelated modalities.
- **Dependencies:** Completion and approval of **UVM Studio v0.1**.
- **Acceptance Criteria:**
  - NLP and Audio pipelines train from random initialization, evaluate on held-out splits, and export independent model bundles without breaking any CV regression tests.
- **Testing Requirements:**
  - Unit, shape, gradient, numerical, convergence, checkpoint, and regression tests for NLP and Audio modules plus full cross-modality regression suite.
- **Documentation Requirements:**
  - Multimodal architecture guide in `docs/`, updated `README.md`, and `CHANGELOG.md` entry for `v1.0.0`.
