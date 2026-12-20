# Changelog

All notable changes to the UVM (Universal Vision Model) ecosystem will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html) for software releases. Development milestones track project goals independently of shipped release versions.

---

## [Unreleased]

### Added
- **Milestone: UVM Deploy v0.1 (`uvm/deploy-0.1` — PR #15, `cf6f69b`):**
  - **Export (`uvm.export`):** Added `ExportConfig`, `ExportArtifact`, `ONNXParityReport`, `ExportReport` (canonical `manifest_hash`), portable `.pt` (`weights_only=True`) and optional `safetensors` weight export/load, atomic deployment bundle staging with SHA-256 verification, and ONNX export (`uvm/export/onnx.py`) with isolated export-only op shims and mandatory `onnxruntime` CPU numerical parity verification.
  - **Standalone Inference & API (`uvm.inference`, `uvm.api.deployment`):** Added `DeployedPredictor`, preprocessing replay (`prepare_inference_inputs`), classification/FCOS postprocessing with coordinate restoration and finite logit checks, and unified `export_for_deployment`, `load_deployed_model`, and `predict_deployed` APIs without importing training/data/instance pipelines.
- **Milestone: UVM Trainer v0.1 (`uvm/trainer-0.1` — PR #14):**
  - Added `uvm.data.splits` (`DatasetSplitManifest`), `uvm.data.transforms` (`SeededTransformProtocol`, `ComposeTransform`), `uvm.data.vision.{splits,converters,augmentations}`, `uvm.evaluation.diagnostics` (`analyze_evaluation`, `compare_evaluations`, `MetricSpec`), and unified `uvm.api` (`prepare_dataset`, `train_model`, `evaluate_model`, `compare_models`).
- **Milestone: UVM Geometry v0.1 (`uvm/geometry-0.1-g1` — PR #13):**
  - Added `uvm.geometry` (`core`, `calibration`, `edges`, `fitting`, `measurement`, `vision_bridge`) supporting 2D primitives, camera/scale/planar calibration, Sobel+NMS+subpixel edges, OLS/Taubin/Fitzgibbon/RANSAC fitting, propagated uncertainty, and tolerance evaluation.
- **Milestone: UVM Vision v0.1 & v0.2 (`uvm/vision-0.1` through `uvm/vision-0.2-c` — PR #9, PR #10, PR #11, PR #12):**
  - Added `uvm.vision` contracts/inputs/annotations/metrics, `uvm.ops.{boxes,fcos,nms}` + focal/GIoU/BCE losses, `UVMClassifier` & `UVMFCOSDetector`, `uvm.data.vision` (Native, YOLO, COCO, Pascal VOC, ImageFolder, EXIF-safe transforms, collation), and `VisionClassificationTask` / `VisionFCOSDetectionTask` with IMI/training/evaluation integration.
- **Milestone: UVM Independent Model Instances (`uvm/imi-1`, `uvm/imi-2-workspace` — PR #7, PR #8):**
  - Added `uvm.instances` providing isolated `trained_models/<model_id>/` workspaces, cross-process locks, workspace registry, generation snapshots, evaluation records, and `ModelInstanceFactory`.
- **Milestone: UVM Core Training Infrastructure Extensions (`core-training` — PR #6):**
  - **Lower-Tier Task Contracts & Sampling (`uvm.core.contracts`, `uvm.core.sampling`, `uvm.core.device`):** Added validated scalar `TaskStepResult` (explicit `loss_reduction` modes `"mean"`, `"sum"`, `"step_mean"`, `"none"`, where `"mean"` and `"sum"` both normalize by window samples $N_W$ across `gradient_accumulation_steps == 1` and `> 1`), `TaskEvalResult`, and `@runtime_checkable TrainableTaskProtocol`; added recursive `move_batch_to_device` (`Tensor`, `Mapping`, `list`, `tuple`, `namedtuple`); added `DeterministicEpochSampler` (strict `num_samples`, `shuffle`, `seed`, `drop_last`, and `epoch` validation on `load_state_dict`), `collate_batch`, and `DeterministicBatchLoader` without global RNG mutation.
  - **Optimizers & Schedulers (`uvm.training.optimizers`, `uvm.training.schedulers`):** Added backward-compatible `param_groups`, `get_lrs()`/`set_lrs()`, and `add_param_group()` across `Optimizer`, `SGD`, and `Adam`, plus decoupled `AdamW` sharing internal adaptive-moment logic; preserved `defaults["lr"]` independently in `set_lrs()` across scheduler steps and post-restore `add_param_group()`, synchronized restored `defaults` and mirror attributes, and validated state keys/entries/tensors under `UVMCheckpointError`. Added per-group `LRScheduler` scaling, unified `WarmupLRScheduler` (`"constant"`, `"cosine"`, `"step"`, `"multistep"`, `"exponential"`, `"linear"`), and strict `LRScheduler.load_state_dict()` validation (`config` types/values, group counts, `base_lrs`, `last_lr`/`last_lrs`) preserving `v0.2` single-group compatibility.
  - **Task-Agnostic Telemetry, Accumulation & Checkpointing (`uvm.training.history`, `callbacks`, `trainer`, `checkpoint`):** Kept `EpochMetrics.train_accuracy` and `BatchMetrics.accuracy` cleanly nullable (`None`, distinct from valid `0.0` in `TrainingHistory.from_dict()` across legacy and `v3` formats), recorded consistent pre-step epoch-entry `EpochMetrics.learning_rate` for both `"epoch"` and `"batch"` schedulers, added `BatchMetrics.metrics`, `"val.<k>"`/`"train.<k>"` routing, and two-phase `CallbackList.on_epoch_end` -> `on_epoch_finalize` snapshots (with exception safety and `ModelCheckpoint` write rollback); extended `Trainer` with `task: TrainableTaskProtocol | None`, consistent `"mean"`/`"sum"`/`"step_mean"`/`"none"` accumulation and metric normalization (`accum == 1` and `> 1`), once-per-update clipping/stepping, and `start_global_step`; bumped `CHECKPOINT_FORMAT_VERSION = 3` (supporting `v1`/`v2`/`v3`) preserving `param_groups`, `callbacks_state_dict`, `global_step`, and `restored_history`.
  - **Tests & Docs:** Added `tests/unit/test_core_contracts_and_sampling.py`, `test_optimizers_and_warmup_scheduler.py`, `test_task_telemetry_history_callbacks.py`, and `tests/integration/test_trainer_accumulation_and_resume.py`, updated `tests/integration/test_core_v0_2_pipeline.py` for pre-step epoch LR consistency, and synchronized [docs/MODULE_REFERENCE.md](docs/MODULE_REFERENCE.md), [docs/DEPENDENCY_GRAPH.md](docs/DEPENDENCY_GRAPH.md), and [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md).
- **Milestone: UVM Backbone v0.1 (`uvm/backbone-0.1` — Merged `58c7c02`):**
  - **Ops & Layers (`uvm.ops.shape`, `uvm.layers.shape`, `uvm.layers.blocks`):** Added pure-tensor `upsample_nearest2d` / `UpsampleNearest2d` (using `repeat_interleave` without `torch.nn.functional.interpolate`), `ConvBNAct`, and `SPPContext`.
  - **Multi-Scale Backbone & Neck (`uvm.architectures.backbone`, `uvm.architectures.neck`):** Implemented task-agnostic `UVMBackbone`, `UVMBackboneConfig`, `BACKBONE_PRESETS` (`micro`, `nano`, `small`, `base`), `BackboneRegistry` / `BACKBONE_REGISTRY`, `build_backbone`, `BackboneComplexityReport` (`UVMBackbone.complexity_report()`), `UVMPANNeckConfig`, and `UVMPANNeck` (`P3`–`P5` bidirectional top-down/bottom-up fusion).
  - **Tests & Docs:** Added unit, `float64` `gradcheck`, registry/complexity-parity, multi-class convergence, and AST dependency-DAG boundary tests (`tests/unit/test_upsample_convbnact_spp.py`, `test_backbone_and_neck.py`, `test_backbone_registry_and_complexity.py`, `tests/gradients/test_gradcheck_backbone_layers.py`, `tests/integration/test_backbone_architecture_boundaries.py`, `tests/convergence/test_backbone_multiclass_convergence.py`), plus [docs/MODULE_REFERENCE.md](docs/MODULE_REFERENCE.md) and [docs/DEPENDENCY_GRAPH.md](docs/DEPENDENCY_GRAPH.md) updates.

---

## [0.2.0] - 2026-12-06 — Milestone: UVM Core v0.2

### Added
- **Milestone: UVM Core v0.2 (`f505324ece3126bbf39e05f06c37e63949219c66` on `main`):**
  - *Validation Summary:* Verified on merged `main` (`f505324`) locally on CPU (`78 passed, 24 CUDA skipped`, `ruff check .` passed, `mypy uvm` passed across 44 source files on `Python 3.11.9` / `torch 2.15.0+cpu`) and on physical Google Colab NVIDIA Tesla T4 (`24/24` CUDA tests passed, `102/102` full suite passed, `ruff` passed, `mypy` passed across 44 source files, `examples/train_core_v0_2.py --device cuda` completed cleanly with `max_abs_diff=0.00e+00` on checkpoint reload on controlled synthetic digits; does not imply real-world dataset generalization).
  - **Normalization & Residual Layers (`uvm.ops.normalization`, `uvm.ops.activations`, `uvm.layers.normalization`, `uvm.layers.blocks`, `uvm.layers.activations`):** Implemented `batch_norm2d` / `BatchNorm2d` (configurable epsilon, momentum/CMA, optional affine parameters, running stats management, `train()` vs `eval()` behavior), `layer_norm` / `LayerNorm` (arbitrary `normalized_shape`, broadcasting, optional affine), `leaky_relu` / `LeakyReLU`, `silu` / `SiLU`, `gelu` / `GELU`, and reusable `ResidualBlock` (identity and strided/channel projection shortcuts, configurable norm/activation/residual scaling).
  - **LR Schedulers & Gradient Clipping (`uvm.training.schedulers`, `uvm.training.clipping`):** Implemented `LRScheduler`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR` (pre-mutation base-LR validation), and `LinearLR` with state save/load and validation; implemented `clip_grad_norm_` (`GradNormStats`, finite and missing grad handling, L_p / L_inf norms) and `clip_grad_value_` (`GradValueStats`); added `Optimizer.get_lr()` / `Optimizer.set_lr()` and validated `defaults["lr"]` restore (`UVMCheckpointError`) in `Optimizer.load_state_dict`.
  - **History, Callbacks & Checkpointing (`uvm.training.history`, `uvm.training.callbacks`, `uvm.training.checkpoint`, `uvm.training.trainer`):** Implemented `TrainingHistory` (losses, metrics, custom scalar metrics, learning rates, epoch durations, atomic JSON save/load, schema consistency checks, `val_accuracy` series gating), `Callback` / `CallbackList` lifecycle (`on_train_*`, `on_epoch_*`, `on_batch_*`), `EarlyStopping`, `ModelCheckpoint`, `LearningRateMonitor`, `ProgressLogger`, `Trainer` integration (accurate epoch vs. post-batch LR recording, gradient clipping, callbacks, resume `start_epoch`), and backward-compatible `CHECKPOINT_FORMAT_VERSION = 2` (accepting v1 and v2 checkpoints, distinguishing portable `CPU <-> CUDA` weight/optimizer/scheduler loads from explicit `restore_rng=True` / opt-in `allow_partial_cuda_rng_restore=True`).
  - **Reproducibility (`uvm.core.reproducibility`):** Added `get_rng_state`, `set_rng_state` (`weights_only=True` checkpoint safe, explicit `allow_partial_cuda_restore` opt-in), `create_generator`, `deterministic_shuffle_indices`, `normalize_experiment_config`, `compute_experiment_config_hash`, `capture_reproducibility_metadata`, and explicit `REPRODUCIBILITY_LIMITATIONS`.
  - **Tests, Example & Docs:** Added unit, `float64` finite-difference gradient, integration, and `@pytest.mark.cuda` suites (`tests/unit/test_normalization.py`, `test_residual_block.py`, `test_schedulers_clipping.py`, `test_history_callbacks_repro.py`, `tests/gradients/test_gradcheck_normalization_and_blocks.py`, `tests/integration/test_core_v0_2_pipeline.py`, `tests/device/test_core_v0_2_cuda.py`), `examples/train_core_v0_2.py`, and [docs/CORE_V0_2_GUIDE.md](docs/CORE_V0_2_GUIDE.md).
- **Milestone: UVM GPU Foundation (merged into `main`):**
  - Extended `uvm.core.device` with `normalize_device`, `devices_match`, `allow_cpu_fallback`, CUDA memory telemetry (`get_cuda_memory_stats`, `reset_cuda_peak_memory_stats`, `empty_cuda_cache`), module/tensor device consistency validators (`get_module_device`, `ensure_module_device`, `ensure_model_and_tensors_on_same_device`), OOM-safe `move_to_device`, and expanded `get_device_info` hardware metadata.
  - Added `Optimizer.to(device)` and per-parameter gradient/state device validation in `SGD` and `Adam`; updated `Trainer`, `evaluate_classifier`, and `load_checkpoint(..., device=...)` for seamless cross-device execution and CPU/CUDA consistency.
  - Updated `UVMParameter.to` and `UVMModule.to` with `non_blocking` support, OOM error wrapping (`UVMDeviceError`), and no-op gradient preservation; updated `set_seed(..., deterministic=True)` to configure `torch.backends.cudnn` determinism when CUDA is available.
  - Added [tests/device/test_gpu_foundation.py](tests/device/test_gpu_foundation.py) and [examples/train_gpu_foundation.py](examples/train_gpu_foundation.py).
  - Authored [docs/UVM_GPU_FOUNDATION.md](docs/UVM_GPU_FOUNDATION.md), [docs/UVM_GPU_VALIDATION.md](docs/UVM_GPU_VALIDATION.md), and [docs/UVM_GPU_TRAINING_GUIDE.md](docs/UVM_GPU_TRAINING_GUIDE.md).

### Changed
- **Core v0.1 Release-Readiness Cleanups (merged into `main`):**
  - Moved `parse_pair` and `assert_finite` into `uvm/core/validation.py` (preserving backward-compatible re-exports in `uvm.ops`) to eliminate cross-boundary private imports.
  - Promoted `calculate_fan_in_and_fan_out` to a public function in `uvm/layers/init.py`.
  - Separated `Flatten` (`uvm/layers/shape.py`) from `MaxPool2d` (`uvm/layers/pooling.py`), and real MNIST IDX parsing (`uvm/data/mnist.py`) from synthetic pattern generation (`uvm/data/synthetic.py`).
  - Simplified `UVMModule.load_state_dict` buffer restoration to iterate `buffer_map` directly and updated `set_seed(..., deterministic=None)` so global deterministic algorithm state is preserved unless explicitly specified.
  - Enriched module-level docstrings across `uvm/` and added regression tests in `tests/unit/test_core_v0_1_cleanups.py`.
- **Documentation & Validation (merged into `main`):**
  - Added `AGENTS.md`, `CLAUDE.md`, `docs/ARCHITECTURE_MAP.md`, `docs/MODULE_REFERENCE.md`, `docs/DATA_FLOW.md`, `docs/DEPENDENCY_GRAPH.md`, `docs/DEVELOPMENT_GUIDE.md`, `docs/DECISION_LOG.md`, `docs/ENGINE_EVOLUTION_ROADMAP.md`, and `docs/CORE_V0_1_VALIDATION_PLAN.md`.
  - Validated `UVMMnistCNN` on the real MNIST IDX dataset (`54,000` train / `6,000` val / `10,000` held-out test) on CPU, achieving `98.73%` held-out test accuracy (`0.0418` loss) in `141.71s`.

---

## [0.1.0] - 2026-12-03 — Milestone: UVM Core v0.1

### Added
- **Core Engine (`uvm.core`):** Implemented `UVMParameter`, `UVMModule`, device resolution (`resolve_device`, `is_cuda_available`, `get_device_info`, `ensure_same_device`), deterministic seeding (`set_seed`), unique `generate_model_id()`, and custom `UVMError` exception hierarchy.
- **Stateless Ops (`uvm.ops`):** Implemented `linear`, `conv2d` (im2col + matmul with stride, padding, dilation, groups), `relu`, `max_pool2d`, `flatten`, `log_softmax`, `cross_entropy_loss`, and `assert_finite`.
- **Layers & Initialization (`uvm.layers`):** Implemented `init` (`zeros_`, `ones_`, `uniform_`, `normal_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`), `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Sequential`, and `CrossEntropyLoss`.
- **Optimizers, Training & Checkpointing (`uvm.training` & `uvm.evaluation`):** Implemented custom `SGD` (with momentum, dampening, weight decay, Nesterov) and `Adam` (bias-corrected first/second moments), `Trainer`, `evaluate_classifier`, atomic `save_checkpoint` / `load_checkpoint` with architecture-hash validation, and `save_independent_model` isolated bundles.
- **Custom Architecture & MNIST Runner (`uvm.architectures`, `uvm.data`, `examples`):** Implemented `UVMMnistCNN`, IDX3/IDX1 binary MNIST parser, deterministic synthetic 28x28 digit benchmark, and `examples/train_mnist_cnn.py`.
- **Verification Suite (`tests`):** Added unit, shape, analytical reference (`Linear`, `Conv2d`, `MaxPool2d`, `SGD`, `Adam`, `CrossEntropyLoss`), `float64` finite-difference gradient checks, `NaN`/`Inf` detection, convergence, checkpoint equivalence, and CPU/CUDA portability tests.

---

## [0.0.1-plan] - 2026-12-03 — Milestone: UVM Foundation

### Added
- Initialized repository directory structure across `uvm/`, `configs/`, `datasets/`, `experiments/`, `trained_models/`, `notebooks/`, `tests/`, `examples/`, and `docs/`.
- Authored [docs/UVM_ARCHITECTURE.md](docs/UVM_ARCHITECTURE.md), [docs/DEVELOPMENT_ROADMAP.md](docs/DEVELOPMENT_ROADMAP.md), [docs/ENGINEERING_STANDARDS.md](docs/ENGINEERING_STANDARDS.md), [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md), [docs/DEPENDENCY_PLAN.md](docs/DEPENDENCY_PLAN.md), and [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md).
- Added [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [CHANGELOG.md](CHANGELOG.md).
