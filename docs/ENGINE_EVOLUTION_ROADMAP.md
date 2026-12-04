# UVM — Independent Engine Evolution Roadmap

**Document Status:** Proposed Architecture Blueprint (Awaiting Project-Owner Approval)  
**Scope:** Long-term transition from initial PyTorch tensor/autograd backing (`UVM Core v0.1` — `v0.1.0`) to an independently owned mathematical, computational, and neural execution stack.

> **Transparency Boundary (`v0.1.0` Current State vs. Future Engines):**
> - **Currently Implemented (`UVM Core v0.1`):** `UVMModule`, `UVMParameter`, device resolution, seeding, `uvm.ops` forward compositions (`linear`, `im2col+matmul conv2d`, `relu`, `max_pool2d`, `flatten`, log-sum-exp `cross_entropy_loss`), custom `SGD`/`Adam`, `Trainer`, `evaluate_classifier`, atomic checkpoints, and `UVMMnistCNN`.
> - **Currently Provided by PyTorch (`v0.1.0`):** Underlying `torch.Tensor` memory buffers, CPU/CUDA primitive kernels (`matmul`, `unfold`, elementwise ops), and **`torch.autograd` reverse-mode differentiation**.
> - **Future Engines Below:** None of the custom autograd, custom tensor storage, custom computational graph IR, or custom runtime engines below are implemented yet. Every engine introduces genuine technical capability without obfuscation or meaningless indirection.

---

## Engine Sequence Overview

1. **UVM Tensor Engine** (`uvm.tensor`)
2. **UVM Autograd Engine** (`uvm.autograd`)
3. **UVM Computational Graph Engine** (`uvm.graph`)
4. **UVM Neural Execution Engine** (`uvm.runtime` / `uvm.ops` kernels)
5. **UVM Optimization Engine** (`uvm.training.optimizers` + `uvm.optim`)
6. **UVM Training Engine** (`uvm.training`)
7. **UVM Architecture Engine** (`uvm.architectures` + `uvm.layers`)
8. **UVM Deployment Engine** (`uvm.export` + `uvm.inference`)

---

## 1. UVM Tensor Engine

- **Purpose:** Own UVM's canonical `UVMTensor` abstraction, shape/stride metadata, dtype promotion, broadcasting rules, and memory-layout semantics rather than exposing raw third-party tensor internals everywhere.
- **Responsibilities:** N-D strided buffer descriptor (`shape`, `strides`, `offset`, `dtype`, `device`), view vs. contiguous copy semantics, explicit broadcasting validation, and backend buffer dispatch (CPU NumPy/C++ or PyTorch/CUDA buffer backends).
- **Internal Architecture:** `UVMTensor` wrapper holding a `Storage` handle, `TensorLayout(shape, strides, offset)`, device descriptor, and optional autograd `Node` pointer.
- **Required Mathematical Foundations:** Linear-algebraic stride arithmetic ($\text{offset} + \sum_i k_i \cdot \text{stride}_i$), broadcasting dimension alignment, numerical dtype promotion lattice (`int64`, `float32`, `float64`).
- **Dependencies:** `uvm.core.exceptions`, `uvm.core.device`, `numpy` / low-level array buffer or PyTorch storage.
- **Proposed Implementation Approach:**
  1. Introduce `UVMTensor` as a thin explicit value type behind `uvm.ops` while keeping `torch.Tensor` storage interoperable during transition.
  2. Implement UVM's own view/slice/transpose/reshape stride verifier and broadcasting validator.
  3. Gradually migrate raw `torch.Tensor` allocations inside `uvm.ops` to `UVMTensor` factories.
- **Testing Strategy:** Stride/offset equivalence tests, non-contiguous view tests, broadcasting error tests (`UVMShapeError`), zero-copy view mutation tests, and CPU/CUDA parity tests.
- **Performance Considerations:** Avoid implicit contiguous copies on `permute`/`transpose`; track `is_contiguous()` explicitly.
- **Risks:** Performance regression if Python-level stride loops replace C/CUDA kernels; mitigated by delegating bulk arithmetic to vectorized C/NumPy/CUDA buffer kernels.
- **Acceptance Criteria:** All `uvm.ops` functions operate on `UVMTensor` with 100% shape/stride test pass rate and zero regression on `UVM Core v0.1` suites.
- **Integration with Existing Components:** `UVMParameter` wraps a leaf `UVMTensor` with `requires_grad=True`; `UVMModule.to()` migrates `Storage` across devices.

---

## 2. UVM Autograd Engine

- **Purpose:** Replace `torch.autograd` with UVM's own explicit reverse-mode automatic differentiation engine.
- **Responsibilities:** Dynamic/recorded `GradEdge` and `GradNode` graph construction during forward pass, `no_grad()` context guard, topological sort, Vector-Jacobian Product (`VJP`) execution, gradient accumulation into leaf `UVMParameter.grad`, and graph retention/release.
- **Internal Architecture:**
  - `GradNode` base class defining `backward(grad_output) -> tuple[Tensor | None, ...]` and `inputs: tuple[GradEdge, ...]`.
  - Per-op backward functions (`LinearBackward`, `Conv2dBackward`, `ReluBackward`, `MaxPool2dBackward`, `LogSoftmaxBackward`, `CrossEntropyBackward`, `BatchNorm2dBackward`).
  - Kahn/DFS post-order topological execution engine inside `uvm.autograd.backward(root, grad_output=None)`.
- **Required Mathematical Foundations:** Multivariate chain rule, VJPs for matrix multiplication ($\nabla_X = \nabla_Y W$, $\nabla_W = \nabla_Y^\top X$), `im2col`/`col2im` transposed patch accumulation for `Conv2d`, indicator routing for `MaxPool2d`, and Jacobian of log-sum-exp cross-entropy ($p - \text{one\_hot}(y)$).
- **Dependencies:** UVM Tensor Engine, `uvm.ops` forward primitives.
- **Proposed Implementation Approach:**
  1. First implement standalone analytical `*_backward` functions in `uvm.ops` verified against `float64` central finite differences and `torch.autograd`.
  2. Wire `GradNode` recording in `uvm.ops` controlled by `uvm.autograd.is_grad_enabled()`.
  3. Switch `UVMParameter` and `Trainer` from `loss.backward()` (PyTorch) to `uvm.autograd.backward(loss)`.
- **Testing Strategy:** `float64` central finite-difference gradient checks on every `GradNode`, diamond-graph accumulation tests (shared weights), in-place mutation version-counter error tests, memory leak tests (graph freed after `backward()`).
- **Performance Considerations:** Free intermediate saved tensors immediately after each `GradNode.backward()` executes unless `retain_graph=True`.
- **Risks:** Subtle bugs in `col2im` accumulation, broadcasting reduction adjoints (summing over broadcasted dims), or memory leaks from cyclic references.
- **Acceptance Criteria:** Full parity (`atol <= 1e-10` in `float64`) against finite differences and `torch.autograd` across `UVMMnistCNN` and residual architectures, with zero PyTorch autograd calls.
- **Integration with Existing Components:** Plugs cleanly behind the documented `uvm.ops` + `UVMParameter` seam (`UVM_ARCHITECTURE.md` Section 2.2) without changing `uvm.layers` or `uvm.training` APIs.

---

## 3. UVM Computational Graph Engine

- **Purpose:** Represent, inspect, validate, and optionally transform UVM computation as an explicit Intermediate Representation (IR) DAG.
- **Responsibilities:** Symbolic/traced graph capture (`Graph`, `IRNode`, `IRValue`), shape/dtype inference across the graph, dead-code elimination, algebraic simplification, and explicit graph visualization/export.
- **Internal Architecture:** SSA-style `Graph` container (`nodes: list[IRNode]`, `inputs`, `outputs`), `ShapeInferencer` pass, and modular `GraphPass` pipeline.
- **Required Mathematical Foundations:** Directed Acyclic Graph topological ordering, Static Single Assignment (SSA) dataflow analysis, interval/shape propagation equations.
- **Dependencies:** UVM Tensor Engine, UVM Autograd Engine (for optional joint forward-backward graph capture).
- **Proposed Implementation Approach:** Start with lightweight explicit graph tracing of `UVMModule.forward()` (supporting `Sequential`, `ResidualBlock`, and `UVMBackbone`) to validate tensor shapes statically and compute exact MACs/memory without running data.
- **Testing Strategy:** Graph round-trip execution equivalence vs. eager `UVMModule.forward()`, topological invariant tests, shape-inference error tests, and complexity-count parity tests.
- **Performance Considerations:** Keep eager execution zero-overhead when tracing is disabled; run graph passes only during compilation, profiling, or export.
- **Risks:** Dynamic Python control flow (`if/for` depending on tensor values) cannot be statically traced cleanly; handle via explicit graph-break or strict static-trace diagnostics (`UVMExportError`).
- **Acceptance Criteria:** Traced graph reproduces eager outputs identically (`atol=0` on deterministic CPU) and drives complexity reporting and export cleanly.
- **Integration with Existing Components:** Feeds **UVM Backbone v0.1** complexity reporting and **UVM Deploy v0.1** ONNX/native graph export.

---

## 4. UVM Neural Execution Engine

- **Purpose:** Execute UVM operators (`conv2d`, `linear`, `batch_norm2d`, pooling, attention) efficiently and deterministically across CPU and CUDA hardware.
- **Responsibilities:** Kernel dispatch registry `(op_name, device_type, dtype) -> kernel`, memory-aware `conv2d` execution (tiled/chunked `im2col` or native C++/CUDA extensions), and numerical safety hooks (`assert_finite`).
- **Internal Architecture:** Operator registry + explicit backend implementations (`cpu_kernels`, `cuda_kernels`, optional C++/PyBind11/CUDA extension modules in later releases).
- **Required Mathematical Foundations:** Blocked GEMM, tiled `im2col`/`col2im`, Welford online variance for normalization, mixed-precision accumulation in `float32`.
- **Dependencies:** UVM Tensor Engine, UVM Computational Graph Engine.
- **Proposed Implementation Approach:** Keep pure-PyTorch-tensor kernels as the portable baseline (`v0.1.0`), add chunked/tiled memory-efficient `im2col` for large resolutions, and introduce compiled C++/CUDA kernels only when benchmarked bottlenecks justify the build complexity.
- **Testing Strategy:** Exact numerical parity against independent naive mathematical references, randomized fuzzing over odd strides/dilations/groups, peak memory benchmarks, and CPU vs. CUDA parity.
- **Performance Considerations:** Prioritize numerical correctness first; optimize memory footprint (chunked `im2col`) before low-level kernel fusion.
- **Risks:** Cross-platform C++/CUDA build toolchain fragility on Windows; mitigate by always retaining a verified pure-Python/tensor fallback kernel.
- **Acceptance Criteria:** All kernels pass `float64` reference tests and run identically on CPU and CUDA hardware within IEEE-754 floating-point tolerances.
- **Integration with Existing Components:** Back-end implementation behind `uvm.ops.*` functions.

---

## 5. UVM Optimization Engine

- **Purpose:** Provide mathematically rigorous optimization, scheduling, regularization, and gradient conditioning algorithms.
- **Responsibilities:** Parameter-group support, `SGD` (momentum/Nesterov), `Adam` / `AdamW` (decoupled weight decay), LR schedulers (`StepLR`, `CosineAnnealingLR`, `LinearWarmupLR`), gradient norm/value clipping, and loss scaling.
- **Internal Architecture:** `Optimizer` base managing `param_groups`, index-keyed `state`, `LRScheduler` stepping hooks, and composable gradient transforms.
- **Required Mathematical Foundations:** First-order momentum dynamics, adaptive moment estimation ($\hat{m}_t, \hat{v}_t$), decoupled weight decay ($\theta_t \leftarrow (1 - \eta \lambda)\theta_t - \dots$), global $L_2$ norm clipping ($\|\mathbf{g}\|_2 \le \tau$).
- **Dependencies:** `uvm.core.UVMParameter`, `uvm.core.exceptions`.
- **Proposed Implementation Approach:** Extend existing `uvm/training/optimizers.py` (`UVM Core v0.1`) incrementally in **UVM Core v0.2** with param groups, schedulers, and clipping while keeping backward compatibility for `state_dict`.
- **Testing Strategy:** Closed-form multi-step analytical tests for every optimizer/scheduler, global-norm bound checks for clipping, `NaN`/`Inf` rejection tests, and checkpoint resumption tests.
- **Performance Considerations:** In-place vectorized moment updates inside `torch.no_grad()` / `uvm.autograd.no_grad()`.
- **Risks:** Subtle coupling between decoupled weight decay and LR scaling; test `AdamW` vs. `Adam` separately with exact analytical formulas.
- **Acceptance Criteria:** Every optimizer/scheduler matches analytical reference equations within `1e-12` (`float64`) and resumes bit-identically from checkpoints.
- **Integration with Existing Components:** Directly extends `uvm/training/optimizers.py` already shipped in `v0.1.0`.

---

## 6. UVM Training Engine

- **Purpose:** Orchestrate reproducible, observable, fault-tolerant training across tasks, datasets, and devices.
- **Responsibilities:** Configurable training loops, callback lifecycle (`EarlyStopping`, `CheckpointCallback`, `MetricsLogger`), structured `TrainingHistory`, deterministic seed/environment snapshots, gradient accumulation, and multi-task loss dispatch.
- **Internal Architecture:** `Trainer` coordinating `DataLoader` -> `Model` -> `TaskLoss` -> `Autograd` -> `Optimizer` -> `Callbacks` -> `Evaluator`, emitting structured `EpochMetrics` and `TrainingHistory`.
- **Required Mathematical Foundations:** Weighted epoch loss aggregation (accounting for variable final batch sizes), moving/best-metric tracking, reproducible RNG state persistence.
- **Dependencies:** `uvm.core`, `uvm.evaluation`, `uvm.training.optimizers`, `uvm.training.checkpoint`, `uvm.data` (**UVM Trainer v0.1**).
- **Proposed Implementation Approach:** Build incrementally on `uvm/training/trainer.py` (`v0.1.0`) by adding callbacks & history in **UVM Core v0.2**, task-loss adapters in **UVM Vision v0.1**, and universal validated data pipelines in **UVM Trainer v0.1**.
- **Testing Strategy:** Callback ordering tests, early-stopping trigger tests, interrupted-run atomic checkpoint recovery tests, determinism tests across identical seeds, and empty/corrupt batch rejection tests.
- **Performance Considerations:** Avoid retaining computation graphs or GPU tensors inside `TrainingHistory` (always convert scalar metrics to Python `float` immediately).
- **Risks:** Callback exceptions leaving models in wrong `train()`/`eval()` state; use `try...finally` state restoration as already implemented in `evaluate_classifier`.
- **Acceptance Criteria:** Reproducible multi-epoch runs across all CV tasks with isolated `trained_models/<model_id>/` outputs.
- **Integration with Existing Components:** Extends `uvm/training/trainer.py` and `uvm/training/checkpoint.py`.

---

## 7. UVM Architecture Engine

- **Purpose:** Compose original, configurable, shape-validated neural architectures across vision and future modalities without copying pretrained models.
- **Responsibilities:** Reusable building blocks (`BatchNorm2d`, `LayerNorm`, `ResidualBlock`), configurable multi-scale `UVMBackbone` (**UVM Backbone v0.1**), task heads (**UVM Vision v0.1**, **UVM Geometry v0.1**), modality families (**UVM Multimodal v0.1**), and analytical MAC/parameter complexity reporting.
- **Internal Architecture:** Registry-backed `ArchitectureConfig` dataclasses paired with `UVMModule` builders and `ModelComplexityReport` inspectors.
- **Required Mathematical Foundations:** Receptive field & stride arithmetic, residual variance-preserving initialization scaling, analytical MACs/FLOPs equations for Conv2d/Linear/Norm layers.
- **Dependencies:** `uvm.core`, `uvm.layers`, `uvm.geometry` (for geometric heads).
- **Proposed Implementation Approach:** Build **UVM Core v0.2** normalization/residual layers first, then **UVM Backbone v0.1** multi-scale pyramid + fusion, then **UVM Vision v0.1** / **UVM Geometry v0.1** task heads.
- **Testing Strategy:** Parameterized multi-resolution shape/stride tests, complexity counter verification against manual hand calculations, deep-stack gradient flow tests, and random-init convergence tests.
- **Performance Considerations:** Provide width/depth multipliers (`tiny`, `small`, `base`) without compromising modular clarity.
- **Risks:** Shape mismatches across multi-scale feature pyramid fusion (`S2`–`S5`); enforce explicit channel & stride assertions in every fusion block.
- **Acceptance Criteria:** Zero copied pretrained weights/architectures, full shape validation, accurate complexity reporting, and verified convergence from random init.
- **Integration with Existing Components:** Builds alongside `uvm/architectures/mnist_cnn.py` (`v0.1.0`).

---

## 8. UVM Deployment Engine

- **Purpose:** Package independent, reproducible, framework-portable model bundles and verify exported inference parity outside training pipelines.
- **Responsibilities:** Self-contained `trained_models/<model_id>/` bundle generation (`safetensors`/native checkpoint, `model_config.json`, `architecture_config.json`, `preprocessing_config.json`, `labels.json`, `training_metadata.json`, `evaluation_metrics.json`), ONNX export, mandatory `onnxruntime` numerical parity verification, and standalone `uvm.inference` runtime.
- **Internal Architecture:** `BundleExporter` + `ONNXParityVerifier` (`uvm/export/`) and lightweight `Predictor` (`uvm/inference/`) decoupled from `uvm.training` and `uvm.data` augmentation pipelines.
- **Required Mathematical Foundations:** Floating-point error bounds ($\max |y_{\text{native}} - y_{\text{onnx}}| \le \text{atol} + \text{rtol}|y_{\text{native}}|$), deterministic preprocessing normalization replay.
- **Dependencies:** `uvm.core`, `uvm.architectures`, `uvm.tasks`, optional `[export]` extras (`safetensors`, `onnx`, `onnxruntime`).
- **Proposed Implementation Approach:** Extend `save_independent_model` (`v0.1.0`) in **UVM Deploy v0.1** with `safetensors`, ONNX graph export, automated `onnxruntime` parity assertions, and generated `INFERENCE.md`.
- **Testing Strategy:** Native vs. ONNX Runtime numerical equivalence tests across batch sizes, corrupted-bundle rejection tests, model-independence isolation tests, and standalone external script execution tests.
- **Performance Considerations:** `Predictor` runs in `eval()` mode with `no_grad()` and deterministic preprocessing only.
- **Risks:** Custom UVM ops (e.g., `Tensor.unfold` `im2col` in `Conv2d` or dynamic heads) failing ONNX export or exhibiting opset incompatibility; test every op explicitly against target ONNX opsets and fail loudly (`UVMExportError`) rather than silently skipping parity checks.
- **Acceptance Criteria:** 100% of exported ONNX models pass automated `onnxruntime` parity checks against native UVM outputs and execute standalone outside `uvm.training`.
- **Integration with Existing Components:** Directly evolves `save_independent_model` and `compute_config_hash` in `uvm/training/checkpoint.py` (`v0.1.0`).
