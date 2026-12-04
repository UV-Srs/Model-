# UVM — Architectural Decision Log (ADRs)

All significant architectural decisions in UVM are recorded here with context, alternatives, rationale, consequences, and trade-offs.

---

## ADR-001: Zero Pretrained Architectures or Weights

- **Status:** Accepted (**UVM Foundation**)
- **Context:** Rapid CV prototyping often wraps `torchvision.models`, `timm`, or pretrained checkpoints.
- **Problem:** Relying on external pretrained backbones prevents UVM from owning its own architectural design, initialization dynamics, and long-term cross-modality engine.
- **Considered Alternatives:** (1) Wrap `torchvision`/`timm` backbones; (2) Mix custom heads on pretrained backbones; (3) Build 100% custom layers and architectures from random initialization.
- **Selected Approach:** Option 3 — zero pretrained architectures or weights; all models initialize randomly via `uvm.layers.init`.
- **Reason for Selection:** Guarantees full architectural independence, transparent mathematical ownership, and clean future evolution.
- **Consequences:** All architectures must be designed, initialized, and stabilized internally; training from scratch requires strong initialization, normalization, and residual engineering (**UVM Core v0.2** & **UVM Backbone v0.1**).
- **Known Trade-offs:** Higher data/training requirement on complex vision tasks compared to ImageNet-pretrained transfer learning.

---

## ADR-002: Custom `UVMModule` & `UVMParameter` Decoupled from `torch.nn`

- **Status:** Accepted (**UVM Core v0.1**)
- **Context:** PyTorch provides `torch.nn.Module` and `torch.nn.Parameter`.
- **Problem:** Subclassing `torch.nn.Module` couples UVM's module tree, serialization, and parameter semantics directly to PyTorch's internal C++/Python lifecycle.
- **Considered Alternatives:** (1) Subclass `torch.nn.Module`; (2) Build standalone `UVMModule` and `UVMParameter` rejecting accidental `torch.nn` assignments.
- **Selected Approach:** Option 2 — `UVMModule` and `UVMParameter` manage parameters, buffers, train/eval modes, device transfers, and strict `state_dict` validation directly.
- **Reason for Selection:** Enforces clean ownership of module lifecycle and creates a stable interface for future custom tensor/autograd engines.
- **Consequences:** Custom `Sequential`, `Linear`, `Conv2d`, etc. cannot be dropped directly into third-party `torch.nn` containers, and `mypy` requires explicit class-level attribute annotations on `UVMModule`.
- **Known Trade-offs:** Small upfront boilerplate for traversal (`named_parameters`, `named_modules`, `to`) in exchange for total framework independence.

---

## ADR-003: Stateless `uvm.ops` Boundary & Initial PyTorch Autograd

- **Status:** Accepted (**UVM Core v0.1**)
- **Context:** UVM intends to eventually own automatic differentiation and computational graph execution, while delivering a mathematically correct initial CV engine in `UVM Core v0.1`.
- **Problem:** Writing a production-ready custom autograd + CUDA kernel stack before validating core layers and training loops delays foundational verification and increases early defect risk.
- **Considered Alternatives:** (1) Build custom autograd immediately inside `UVM Core v0.1`; (2) Embed PyTorch `torch.nn.functional` directly inside layers; (3) Isolate stateless math inside `uvm.ops` backed initially by PyTorch tensor ops and `torch.autograd`.
- **Selected Approach:** Option 3 — isolate stateless ops in `uvm.ops` while transparently using `torch.Tensor` kernels and `torch.autograd` initially.
- **Reason for Selection:** Balances immediate mathematical verification (`float64` `gradcheck`) with a clean swap boundary (`uvm.ops` + `UVMParameter`) for future `uvm.autograd` integration.
- **Consequences:** Layers, architectures, and optimizers never call `torch.autograd.Function` directly; UVM transparently documents that PyTorch provides autograd in `v0.1.0`.
- **Known Trade-offs:** Runtime gradient calculation remains dependent on PyTorch until the **UVM Autograd Engine** milestone is implemented.

---

## ADR-004: Pure-Tensor `im2col` + Grouped `matmul` for `Conv2d`

- **Status:** Accepted (**UVM Core v0.1**)
- **Context:** Implementing custom `Conv2d` without calling `torch.nn.Conv2d`.
- **Problem:** Naive Python loops over pixels are prohibitively slow even for small CNNs, while calling `torch.nn.Conv2d` violates engine ownership.
- **Considered Alternatives:** (1) Naive Python loops; (2) `torch.nn.functional.conv2d`; (3) Explicit zero-padding + `Tensor.unfold` (`im2col`) with dilation slicing and grouped `torch.matmul`.
- **Selected Approach:** Option 3 — pure `torch.Tensor` operations (`new_zeros`, `unfold`, stride slicing, `reshape`, `permute`, `matmul`).
- **Reason for Selection:** Transparent, supports arbitrary `stride`, `padding`, `dilation`, `groups`, and `bias`, avoids `torch.nn` completely, and verified against an independent nested-loop reference within `1e-12`.
- **Consequences:** Vectorized execution fast enough for MNIST CNN training on CPU while remaining purely UVM-implemented math.
- **Known Trade-offs:** Materializes unfolded patch columns in memory (`O(N * C_in * kH * kW * H_out * W_out)`), using more activation memory than fused C++/cuDNN convolution kernels.

---

## ADR-005: Numerically Stabilized Log-Sum-Exp `CrossEntropyLoss` & Fail-Loud `UVMNumericalError`

- **Status:** Accepted (**UVM Core v0.1**)
- **Context:** Naive `log(softmax(z))` overflows or underflows on large logits (`1e4`, `-1e4`), and `NaN` values can silently corrupt long training runs.
- **Problem:** Silent numerical divergence wastes compute and masks implementation bugs.
- **Considered Alternatives:** (1) Direct `exp / sum`; (2) `torch.nn.CrossEntropyLoss`; (3) Explicit log-sum-exp stabilization paired with `assert_finite` raising `UVMNumericalError`.
- **Selected Approach:** Option 3 in `uvm/ops/losses.py` and checked during `Trainer`, `evaluate_classifier`, `SGD`, and `Adam`.
- **Reason for Selection:** Exact mathematical stability on extreme logits (`[-1e4, 1e4]`) and immediate fault isolation when `NaN`/`Inf` appears.
- **Consequences:** Every forward/loss/optimizer step incurs a lightweight `torch.isfinite` check.
- **Known Trade-offs:** Negligible overhead on small/medium batches; could be made configurable only after profiling if ultra-high-throughput GPU bottlenecks ever arise.

---

## ADR-006: Index-Keyed Custom `SGD` & `Adam` State for Deterministic Resumption

- **Status:** Accepted (**UVM Core v0.1**)
- **Context:** Optimizers maintain per-parameter state (momentum buffers, Adam $m_t / v_t$ tensors and step counters).
- **Problem:** Keying state by Python `id(param)` fails across process restarts and checkpoint loads.
- **Considered Alternatives:** (1) Key by `id(param)`; (2) Key by deterministic parameter index `0..N-1` alongside `optimizer_type` and `param_count` validation.
- **Selected Approach:** Option 2 in `uvm/training/optimizers.py`.
- **Reason for Selection:** Guarantees deterministic serialization and strict validation (`UVMCheckpointError`) on `load_state_dict`.
- **Consequences:** Resuming an optimizer requires matching parameter ordering and count.
- **Known Trade-offs:** Adding/removing parameters between checkpoints requires explicit new optimizer initialization rather than partial state loading.

---

## ADR-007: Unique `model_id` Bundles & Atomic `os.replace` Checkpointing

- **Status:** Accepted (**UVM Core v0.1**)
- **Context:** Requirement for complete model independence—training one model must never overwrite another model's weights or metadata.
- **Problem:** Writing directly to static filenames (`model.pt`) risks data loss on concurrent runs or interrupted writes.
- **Considered Alternatives:** (1) Overwrite a single checkpoint path; (2) Write to `trained_models/<model_id>/` using temp files + `os.replace` and fail if `<model_id>` already exists.
- **Selected Approach:** Option 2 via `generate_model_id` and `save_independent_model` with SHA-256 `architecture_hash` verification on load.
- **Reason for Selection:** Eliminates accidental overwrites, prevents half-written corrupt checkpoints, and catches mismatched model/checkpoint loads immediately.
- **Consequences:** Every saved run produces a self-contained directory; resuming in-place requires explicitly writing to a checkpoint path rather than `save_independent_model`.
- **Known Trade-offs:** Slightly higher disk usage across repeated experiments until model pruning/retention policies are added in **UVM Studio v0.1**.

---

## ADR-008: Named Milestones & Semantic Versioning Separation

- **Status:** Accepted (**UVM Foundation**)
- **Context:** UVM has a multi-year roadmap spanning core engine, backbone, vision tasks, geometry, trainer, deploy, studio, and multimodal expansion.
- **Problem:** Generic `Phase 1` / `Phase 2` labels drift in meaning and conflate planning stages with software release versions.
- **Considered Alternatives:** (1) Numbered phases; (2) Ten named development milestones (`UVM Foundation` through `UVM Multimodal v0.1`) mapped cleanly to Semantic Versioning (`v0.1.0`–`v1.0.0`).
- **Selected Approach:** Option 2 across all docs, branches, changelogs, and agent planning.
- **Reason for Selection:** Provides unambiguous human- and AI-readable alignment between engineering goals and released versions.
- **Consequences:** All docs and commits use named milestones and SemVer tags consistently.
- **Known Trade-offs:** None.
