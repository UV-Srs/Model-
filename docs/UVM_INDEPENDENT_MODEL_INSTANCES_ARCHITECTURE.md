# UVM Independent Model Instances v0.1 — Architecture Design Proposal

**Document Status:** `Final Revised Design Proposal (Awaiting Independent Owner Approval — Not Yet Approved or Implemented)`
**Baseline Branch / Commit:** `main` @ `083e3f3` (includes `UVM Core v0.1`, `UVM GPU Foundation`, `UVM Core v0.2`, `UVM Backbone v0.1`, and `UVM Core Training Infrastructure Extensions`)
**Target Scope:** Structural multi-instance isolation, identity, registry/factory, configuration/schema binding, workspace consistency, RNG continuity, transactional lease refresh, and safe device/lifecycle management—without implementing task-specific heads/losses (**UVM Vision v0.1**) or pretrained weights.

---

## 1. Problem Statement & Design Goals

### 1.1 Verified Gaps in the Current Baseline (`main` @ `083e3f3`)

Inspection of the merged `main` codebase shows solid foundational modules—`generate_model_id` (`uvm/core/identity.py`), `BackboneRegistry` (`uvm/architectures/backbone.py`), `TrainableTaskProtocol` (`uvm/core/contracts.py`), isolated `DeterministicEpochSampler` (`uvm/core/sampling.py`), per-group `Optimizer` (`uvm/training/optimizers.py`), hardened `LRScheduler`/`WarmupLRScheduler` (`uvm/training/schedulers.py`), two-phase `CallbackList` (`uvm/training/callbacks.py`), and `CHECKPOINT_FORMAT_VERSION = 3` (`uvm/training/checkpoint.py`)—but **no instance-level boundary binds them into an isolated lifecycle**:

1. **Loose Unbound Orchestration:** Callers manually wire 8+ mutable objects (`model`, `task`, `optimizer`, `scheduler`, `history`, `callbacks`, `sampler`, `labels`, `checkpoint_path`). Nothing verifies that `optimizer.params` belong exclusively to one `model`, that callbacks/histories are not reused across models, or that checkpoints match a specific `model_id` and complete `OutputSchema`.
2. **Shallow Task-Output & Vocabulary Binding:** `save_checkpoint` hashes only `architecture_config` (`architecture_hash`), and `save_independent_model` persists `labels.json` as an unvalidated `Mapping` requiring a class dict even for class-independent tasks (such as counting or physical regression). Two distinct models sharing an architecture preset (for example, a 4-class PPE detector vs. a 4-class Insulation Pipe detector) can load each other's checkpoints silently without raising `UVMCheckpointError`.
3. **One-Shot Bundle vs. Resumable Workspace Gap:** `save_independent_model()` fails if `trained_models/<model_id>/` exists, cannot manage repeated epoch checkpoints (`gen_<N>/`) inside one active model workspace, lacks reader/writer/recovery snapshot coordination, and writes `model.pt` with `callbacks=None` and `global_step=None`.
4. **Process-Global RNG Coupling & Continuation Gap:** `set_seed()`, `get_rng_state()`, `set_rng_state()`, and weight initialization functions in `uvm/layers/init.py` currently rely on process-global Python/NumPy/PyTorch RNG state rather than accepting explicit per-instance `torch.Generator` handles and persisting full RNG/sampler stream state across checkpoints.

### 1.2 Design Goals

- Provide a first-class **`ModelInstance`** aggregate owning every artifact and mutable state of one independent AI model project (identity, optional vocabulary, validated immutable `OutputSchema`, dataset reference, preprocessing spec, architecture spec, `UVMModule`, `TrainableTaskProtocol` adapter, `Optimizer`, `LRScheduler`, `TrainingHistory`, `CallbackList`, `DeterministicEpochSampler`, `ScopedRNGContext`, and `InstanceWorkspace`).
- Support both **class-based tasks** (`ClassVocabulary`) and **class-independent tasks** (`OutputSchema`, `vocabulary=None`) without embedding detection-specific assumptions.
- Enforce reliable, hash/identity-free ownership validation (including buffers, lazy optimizer states, and transactional post-move lease refreshes) without global mutable registries or `WeakKeyDictionary` pitfalls.
- Guarantee consistent workspace read/write/recovery/compaction coordination across Linux and Windows filesystems, exact in-scope RNG stream continuation, full task/schema verification, and honest best-effort rollback on device transfer errors.

---

## 2. Proposed Package & Directory Structure

To preserve strict DAG layering (`uvm.core` never imports higher modules; `uvm.evaluation` never imports `uvm.training`; no lower-tier package ever imports `uvm.instances`), lower-tier immutable contracts belong in `uvm/core/`, optional generator plumbing sits in `uvm/layers/init.py`, the schema-validated legacy classification adapter sits cleanly in `uvm/evaluation/tasks.py` (preventing `uvm.training <-> uvm.evaluation` cycles), and multi-package orchestration sits in `uvm/instances/`:

```text
uvm/
├── core/
│   ├── identity.py          # Existing generate_model_id + ModelIdentity / slug validators
│   ├── schema.py            # NEW: Deeply immutable ClassVocabulary + generic OutputSchema + canonical hashes
│   ├── specs.py             # NEW: Deeply immutable ModelSpec, DatasetReference, PreprocessingSpec, BindingHashes
│   └── reproducibility.py   # Existing global helpers + ScopedRNGContext (state_dict / load_state_dict)
├── layers/
│   └── init.py              # Extended: optional `generator: torch.Generator | None = None`
├── evaluation/
│   └── tasks.py             # NEW: Schema-validated `LegacyClassificationTask` (extracted from `uvm/training/trainer.py`)
├── training/
│   └── checkpoint.py        # Existing v3 checkpointing + optional `instance_binding` & scoped RNG persistence
└── instances/               # NEW: High-level instance lifecycle & isolation package
    ├── __init__.py          # Public exports
    ├── registry.py          # ModelBuilderRegistry (stateless recipes) & WorkspaceCatalog (disk-backed)
    ├── workspace.py         # InstanceWorkspace (layout, lock levels, snapshot pointers, recovery, compaction)
    ├── instance.py          # ModelInstance aggregate root, lifecycle state machine & transactional lease refresh
    └── factory.py           # ModelInstanceFactory (create, resume, load_for_evaluation, record_evaluation)
```

### On-Disk Isolated Instance Workspace Layout

```text
trained_models/
└── <model_id>/                         # e.g., uvm_det_ppe_detector_20261207_214500_a1b2c3d4/
    ├── .admission_recover.lock         # Level 0 O_EXCL recovery lock {pid, process_start_id, tid, hostname, nonce, purpose="recover"}
    ├── .recover_takeover.lock          # Transient O_EXCL guard serializing dead-recovery takeover (no ABA race)
    ├── .recovery_journal.json          # Atomic checkpointed recovery state marker (removed when recovery finishes)
    ├── .instance.lock                  # Level 1 O_EXCL session writer/compactor/recovery lock {pid, process_start_id, tid, hostname, nonce, purpose}
    ├── .reader_admission.lock          # Level 2 short-lived O_EXCL gate coordinating reader pins, writer admission & compaction
    ├── .readers/                       # Level 3 concurrent pin markers (<pid>_<tid>_<uuid4>.<strict|snapshot>.gen_<K>.lock)
    ├── committed_snapshot.json         # Atomically replaced pointer to latest committed generation
    ├── model_config.json               # Immutable creation identity + model_id + binding hashes
    ├── architecture_config.json        # Immutable architecture registry name + hyperparameters + hash
    ├── output_schema.json              # Immutable OutputSchema (task_type, fields, optional class meta)
    ├── labels.json                     # Written when ClassVocabulary is present (classes + vocab_hash)
    ├── preprocessing_config.json       # Immutable input channels/size/normalization stats + hash
    ├── dataset_ref.json                # Immutable provenance metadata + split hash (no raw samples)
    ├── training_metadata.json          # Static trainer/optimizer/scheduler/seed/device config + git SHA
    ├── checkpoints/
    │   ├── gen_000001/                 # Strictly write-once, immutable committed generation folder
    │   │   ├── model.pt                # Self-contained v3 checkpoint (generation_id + instance_binding)
    │   │   ├── training_history.json   # Generation-matched TrainingHistory JSON
    │   │   └── snapshot_meta.json      # generation_id, epoch, global_step, SHA-256 digests, binding hashes
    │   └── .tmp_gen_000002_<nonce>/    # Staging directory; ignored by all readers and cleaned on resume
    └── evaluations/                    # Immutable evaluation records decoupled from committed gen_<N>/
        ├── eval_20261207T220500Z_1234_9f8e7d6c5b4a3210fedcba9876543210.json
        └── latest_evaluation.json      # Atomically replaced pointer to latest evaluation record
```

---

## 3. Component Responsibilities

| Component | Module | Owns | Explicitly Does NOT Own |
| :--- | :--- | :--- | :--- |
| **`ClassVocabulary` & `OutputSchema`** | `uvm/core/schema.py` | Optional ordered class names (`vocab_hash`) and/or generic task output contract (`task_type`, output fields/units, `schema_hash`) | Prediction NMS, pixel decoding, dataset parsers |
| **`ModelIdentity` & `ModelSpec`** | `uvm/core/identity.py`, `uvm/core/specs.py` | Unique `model_id`, optional `project_name`, immutable architecture/preprocessing/dataset/training metadata & `BindingHashes` | Live tensors, file locks, training loops |
| **`ScopedRNGContext`** | `uvm/core/reproducibility.py` | Isolated `torch.Generator(cpu/cuda)`, `random.Random`, and `np.random.Generator` seeded per instance | Process-global `torch` / `cudnn` determinism flags |
| **`ModelBuilderRegistry`** | `uvm/instances/registry.py` | Mapping from builder names -> stateless constructor callables `(ModelSpec, device, dtype, generator) -> UVMModule` | Live mutable model/optimizer objects |
| **`WorkspaceCatalog`** | `uvm/instances/registry.py` | Non-global, directory-scoped disk discovery (`WorkspaceCatalog(root_dir)`) | Shared process-global instance maps or caches |
| **`InstanceWorkspace`** | `uvm/instances/workspace.py` | Lock hierarchy (`Level 0..3`), `_WriterLease` token checks, atomic writes, compaction gate, committed snapshot protocol, journaled crash recovery, binding verification | Optimization math, task step execution |
| **`ModelInstance`** | `uvm/instances/instance.py` | Aggregate lifecycle state, session-scoped `_WriterLease` ownership (`create`/`resume` -> `close`), isolated runtime components, ownership verification, device transfer | Cross-model indexing, UI/API endpoints |
| **`ModelInstanceFactory`** | `uvm/instances/factory.py` | Writable session creation/resumption (`create`, `resume`), rollback on init error, read-only evaluation opening, unlocked evaluation recording (`record_evaluation`) | Custom autograd or loss formulas |

---

## 4. Model-Instance Lifecycle & Failure Recovery

Checkpointing is modeled explicitly as a repeatable **in-training event**, and a **session-scoped writer lock (`.instance.lock`)** is held continuously from `create()` / `resume()` until `close()` (while error/cleanup transitions guarantee locks and lifecycle state cannot silently leak):

```mermaid
stateDiagram-v2
    [*] --> SPEC_VALIDATED: "ModelSpec + OutputSchema validated"
    SPEC_VALIDATED --> INITIALIZED: "acquire .instance.lock (_WriterLease) + init UVMModule (rollback dir on error)"
    INITIALIZED --> TRAINING: "Trainer.fit() begins (reuses _WriterLease)"
    TRAINING --> TRAINING: "internal checkpoint() (reuses _WriterLease) -> promote gen_<N> + committed_snapshot"
    TRAINING --> PAUSED: "clean stop / interruption at committed generation (_WriterLease still held until close)"
    TRAINING --> EVALUATED: "fit() completes + evaluate() (reuses _WriterLease)"
    INITIALIZED --> EVALUATED: "evaluate() (or read-only load_for_evaluation with _WriterLease=None)"
    PAUSED --> TRAINING: "same session inst.train() OR after close() -> Factory.resume(model_id)"
    PAUSED --> EVALUATED: "inst.evaluate() OR load_for_evaluation()"
    EVALUATED --> EXPORT_READY: "finalize_bundle()"

    INITIALIZED --> FAILED: "unrecoverable init / device transfer error (retains lock until close)"
    TRAINING --> FAILED: "exception during step / checkpoint / device transfer (retains lock until close)"
    EVALUATED --> FAILED: "unrecoverable device transfer error (retains lock until close)"
    FAILED --> CLOSED: "close() / __exit__ releases _WriterLease (.instance.lock) & Scope leases"

    INITIALIZED --> CLOSED: "close() / __exit__ releases _WriterLease & Scope leases"
    PAUSED --> CLOSED: "close() / __exit__ releases _WriterLease & Scope leases"
    EVALUATED --> CLOSED: "close() / __exit__ releases _WriterLease & Scope leases"
    EXPORT_READY --> CLOSED: "close() / __exit__ releases _WriterLease & Scope leases"
```

### Explicit Lifecycle, Session Lock & Failure Recovery Guarantees
1. **Creation Failure (`SPEC_VALIDATED -> INITIALIZED`):** If architecture construction, random initialization, or initial manifest writing raises, `ModelInstanceFactory.create()` releases `.instance.lock` and removes the partially created `<model_id>` directory cleanly before re-raising.
2. **Session-Scoped Writer Lock & Reentrant-Free Checkpointing:**
   - A writable `ModelInstance` acquired via `Factory.create()` or `Factory.resume()` holds an active `_WriterLease` backed by `.instance.lock` (`O_CREAT | O_EXCL`, `purpose="writer_session"`) for its **entire writable lifetime until `close()`**.
   - During `TRAINING` (and `INITIALIZED`/`PAUSED`), internal `checkpoint()` calls **reuse `self._writer_lease` directly** (passing the lease token to `InstanceWorkspace` and validating matching `lock_nonce`) rather than calling `O_EXCL` again—eliminating self-deadlock on nested calls.
3. **Training & Checkpoint-Write Exceptions (`FAILED` Behavior):**
   - Callback/training/device-rollback failures skip checkpoint finalization (preserving two-phase `CallbackList.on_epoch_end` -> `on_epoch_finalize`), mark in-memory lifecycle `FAILED`, and leave `committed_snapshot.json` + previously committed generations intact on disk.
   - **In `FAILED` state:** The instance **retains `.instance.lock`** momentarily so no concurrent writer can sneak into an uncleaned workspace while cleanup runs, **rejecting** subsequent `train()`, `checkpoint()`, `evaluate()`, and `to()` (`UVMConfigError`). Calling `close()` / `__exit__()` releases local leases and `.instance.lock` (`-> CLOSED`) so `Factory.resume()` can cleanly open a new session from the last committed snapshot.
   - Checkpoint write failures roll back `ModelCheckpoint.best_score`, `best_epoch`, and `last_saved_path`, remove any incomplete `.tmp_gen_*` staging folder, and re-raise `UVMCheckpointError`.
4. **Pause, Idempotent Closure (`CLOSED`) & Cross-Session Resume:**
   - Ending or interrupting training in memory leaves the open writable handle in `PAUSED` (ready for `evaluate()`, `checkpoint()`, or resuming `train()` inside the same locked session). Before another process (or second factory handle) can open the workspace for writing via `Factory.resume()`, the current owner **must** call `close()` (or exit `with inst:`).
   - Calling `close()` invalidates `self._writer_lease`, clears `InstanceScope` leases, removes `.instance.lock` (only if on-disk `nonce` matches `self._writer_lease.nonce`), and sets state to `CLOSED`. Any subsequent `train()`, `checkpoint()`, `evaluate()`, or `to()` on a `CLOSED` instance fails loudly with `UVMConfigError`; repeated `close()` calls are safe no-ops.

---

## 5. Model Registry, `InstanceScope` Boundaries & Ownership Lifecycle

### 5.1 Stateless Recipe Registry, `WorkspaceCatalog` & Standardized `instance_scope`

- **`ModelBuilderRegistry`** stores only stateless constructor recipes (`name -> callable`)—mirroring `BackboneRegistry` (`uvm/architectures/backbone.py`)—with an explicit default immutable-after-registration preset map plus caller-constructed isolated registries. No live `UVMModule`, `Optimizer`, or `ModelInstance` is ever registered globally.
- **`WorkspaceCatalog(root_dir)`** queries the filesystem explicitly without holding in-memory mutable singletons.
- **Standardized `instance_scope` Parameter & Explicit Ownership Domain:**
  - `ModelInstanceFactory` standardizes the optional scope argument name as **`instance_scope: InstanceScope | None = None`**.
  - **`InstanceScope` contains zero process-global mutable ownership registries.** Cross-factory ownership detection within a single Python process occurs **if and only if** the callers pass the exact same `InstanceScope` instance (`ModelInstanceFactory(..., instance_scope=shared_scope)`).
  - Independently constructed `ModelInstanceFactory()` objects (with `instance_scope=None`) create distinct internal `InstanceScope` instances and intentionally do **not** provide cross-factory ownership detection across separate scopes.

### 5.2 Reliable Parameter, Buffer, Optimizer-State & Object Ownership Validation

A global `WeakKeyDictionary` is explicitly **rejected** because: (a) PyTorch `Tensor.__eq__` returns elementwise boolean tensors and breaks hash/equality contracts; (b) mutable or `@dataclass(eq=True)` custom `Callback` / `TrainableTaskProtocol` / `TrainingHistory` instances are frequently **unhashable** (`TypeError: unhashable type`); and (c) global mutable registries violate zero-global-state rules. Relying exclusively on `id(parameter)` or `UVMModule.parameters()` / `buffers()` is equally insufficient, because: (1) `UVMModule.named_parameters()` and `named_buffers()` (`uvm/core/module.py`) deduplicate by `seen: set[int]` (`id(tensor)`), concealing duplicate slot assignments if checked only via those iterators; and (2) distinct `UVMParameter` / buffer / optimizer-state tensors (`t1 is not t2`) can wrap aliased views or slices backed by the same underlying tensor storage.

Ownership validation therefore enforces four comprehensive tiers of checks across all mutable runtime objects:

1. **Raw Non-Deduplicated Traversal & Supported Storage Layout Policy:**
   - **Parameters, Buffers & Submodules:** `InstanceScope` traverses the raw module hierarchy (`module._modules`, `module._parameters`, `module._buffers`) **without `id()` deduplication**—catching shared submodule instances (`id(submod)`), duplicate parameter/buffer slot bindings inside a single model (`UVMConfigError` unless explicitly permitted in future weight-tying specs; forbidden in v0.1), and shared parameters or mutable buffers (including BatchNorm `running_mean`, `running_var`, `num_batches_tracked`) across active instances.
   - **Optimizer State Tensors:** Every tensor entry stored inside `optimizer.state` (e.g., SGD momentum buffers, Adam `exp_avg` / `exp_avg_sq` / `max_exp_avg_sq`) is enumerated whenever present (initially at construction/resume **and dynamically after `optimizer.step()`**—never assuming optimizer state already exists at construction time!).
   - **Explicitly Supported Layouts & Fail-Loud Rejection:** UVM v0.1 supports **only standard materialized dense `torch.strided` CPU/CUDA tensors** (`tensor.layout == torch.strided` and `not tensor.is_meta`). Any parameter, buffer, or optimizer state tensor with an unsupported layout (`sparse_coo`, `sparse_csr`, `sparse_csc`, `sparse_bsr`, `sparse_bsc`, quantized/nested/wrapper tensor subclasses whose storage cannot be inspected reliably, or `meta` virtual tensors) is **rejected upfront with `UVMConfigError`** rather than claiming unverified isolation.
2. **Distinguishing Tensor Object Identity, Storage Identity & Byte Spans (Parameters, Buffers, Optimizer States):**
   - *Case A — Identical object (`t1 is t2`):* Rejected across distinct raw parameter/buffer slots within a model, across `optimizer.param_groups` / `optimizer.state`, and across live instances in the same `InstanceScope` by tracking `id(obj)`.
   - *Case B — Distinct tensor objects sharing underlying storage (`t1 is not t2`):* For every materialized underlying tensor (`param.data`, raw `_buffers[name]`, and `optimizer.state` tensor `t`):
     1. **Zero-Sized Tensors vs. Zero Storage Pointers:** Empty tensors (`t.numel() == 0`) carry no mutable backing heap storage and are verified via `id(obj)` ownership only, excluded from `(device_key, storage_ptr)` indexing. Conversely, any non-empty tensor (`t.numel() > 0`) with `storage.data_ptr() == 0` or `storage.nbytes() == 0` fails loudly with `UVMConfigError`.
     2. **Storage Identity Key & Alias Policy:** Extract `storage = t.untyped_storage()` and compute normalized `device_key = (norm_dev.type, norm_dev.index if norm_dev.index is not None else 0)`, `storage_ptr = int(storage.data_ptr())`, and `storage_nbytes = int(storage.nbytes())`.
        - *Cross-Instance Rule:* Across two active `ModelInstance`s in an `InstanceScope`, **forbid any shared `(device_key, storage_ptr)` unconditionally** across all parameters, buffers, and optimizer states—even for disjoint slices—because tensor lifecycles, gradient accumulation, in-place buffer updates (e.g., BatchNorm), optimizer steps, and `.to(device)` operate at storage/device granularity.
        - *Intra-Instance Byte-Span Rule:* Within one `ModelInstance`, compute occupied byte bounds `[offset_bytes, end_bytes)` (`storage_offset * element_size` and maximal strided span) whenever distinct raw parameters, buffers, or optimizer states share `(device_key, storage_ptr)`. State tensors sharing storage with model weights, model buffers, or other optimizer state tensors, as well as overlapping/disjoint parameter/buffer aliases, are rejected in UVM v0.1 (`UVMConfigError`).
   - *Case C — Independent storage:* Separate `UntypedStorage` allocations (`storage_ptr` disjoint or on distinct normalized devices) pass ownership validation.
3. **Strong Storage & Mutable Task/Callback/History Retention (No Transient `UntypedStorage` Weakrefs):**
   - Because `tensor.untyped_storage()` can allocate a fresh transient Python wrapper around C++ storage, `InstanceScope` never relies on `weakref.finalize` of that transient wrapper. Instead, `_LeaseRecord` (keyed by `model_id`) retains **strong references** to: (a) `tuple[torch.UntypedStorage, ...]` across all non-empty parameters, buffers, and optimizer states, and (b) all leased runtime objects (`model`, `optimizer`, `scheduler`, `history`, `callbacks`, `task`) until explicit `ModelInstance.close()` (or `scope.release(model_id)`).
   - Holding strong references prevents CPU/CUDA allocator `storage_ptr` reuse and Python `id(obj)` reuse for the exact lease lifetime, and isolates **unhashable / non-weakref** user tasks and callbacks strictly via `id(obj)` without calling `hash(obj)` or `obj == other`.
   - **Mutable Task/Callback Boundary:** `InstanceScope` enforces `id(obj)` exclusivity for `TrainableTaskProtocol`, `Callback`, `CallbackList`, and `TrainingHistory`, and inspects exposed `UVMModule` / `UVMParameter` / tensor fields if `task` or a `callback` is a `UVMModule`. Arbitrary opaque Python/C-extension attributes hidden inside custom third-party task/callback objects cannot be deeply traversed without source cooperation; untrusted or deeply stateful shared external libraries require subprocess isolation.
4. **Optimizer Lifecycle & 5-Point Mismatch Detection:**
   - Walk **all** entries `(g_idx, p_idx, p)` inside `optimizer.param_groups` (without set deduplication) and raw model parameters (`raw_model_params`, no `seen` suppression):
     1. *Duplicate optimizer parameter entries:* Detected immediately if `id(p)` appears more than once across `optimizer.param_groups` (`UVMConfigError`).
     2. *Missing model parameters:* Detected via `raw_model_param_ids - opt_param_ids` (`UVMConfigError`).
     3. *Foreign parameters outside the model:* Detected via `opt_param_ids - raw_model_param_ids` (`UVMConfigError`).
     4. *Lazy optimizer-state tensors (e.g., Adam/AdamW `exp_avg`, `exp_avg_sq`):* Detected dynamically after **every** `optimizer.step()` inside `train()` (and on checkpoint resume) whenever `optimizer.state` gains new state keys/tensors or storage handles change, invoking transactional lease refresh immediately.
     5. *State tensors sharing storage with weights/buffers/other states:* Detected by checking every `optimizer.state` tensor's `(device_key, storage_ptr)` and byte span against all candidate parameter/buffer/state entries AND against all foreign leases in `InstanceScope`.
   - Also verifies `scheduler.optimizer is optimizer`, `len(scheduler.base_lrs) == len(optimizer.param_groups)`, and `ModelCheckpoint.model_id == TrainingHistory.metadata["model_id"] == identity.model_id`.

### 5.3 Transactional Ownership-Lease Refresh & Fast Change Detection (`InstanceScope.refresh_lease`)

Device moves (`to(device)`), best-effort rollbacks (`to(source_device)`), lazy first-step optimizer allocations (`Adam`/`AdamW` creating `exp_avg` & `exp_avg_sq` inside `self.state.setdefault(idx, {})` on first `.step()` with active gradients in `uvm/training/optimizers.py`), and newly materialized parameters/buffers can replace underlying `torch.UntypedStorage` handles or add new tensors during an instance's lifetime. At the same time, running a full recursive module + cross-instance storage scan after every steady-state batch when no tensors or storages changed adds unnecessary overhead.

1. **Exact Refresh Trigger Points & Unnecessary-Refresh Avoidance:**
   - **Always Triggered Unconditionally:**
     - Upon completion of `ModelInstance.to(device)` (registering newly allocated target storages).
     - Upon completion of best-effort `.to(source_device)` rollback (re-registering restored storages before raising `UVMDeviceError(..., recovered_to=source_device)`).
     - After checkpoint restoration (`ModelInstanceFactory.resume()`).
   - **Fast Post-Step Fingerprint Gate Inside `ModelInstance.train()`:**
     - Maintain a lightweight cached `_OptimizerOwnershipFingerprint` recording `len(optimizer.state)`, raw `param_groups` tensor count, and an ordered tuple of `(param_idx, key, id(tensor), int(tensor.untyped_storage().data_ptr()), normalize_device(tensor.device))` for all tensor entries currently inside `optimizer.state`.
     - After each `optimizer.step()` boundary, recompute only this lightweight `optimizer.state` fingerprint (`O(|optimizer.state|)` pointer comparison, zero recursive `module._parameters` / `module._buffers` traversal and zero cross-instance `_LeaseRecord` rebuilds).
     - **If the fingerprint is unchanged** (steady-state steps after initial materialization, e.g., `Adam` steps $2..N$): **skip full `InstanceScope.refresh_lease()` completely**.
     - **If the fingerprint changed** (first-step lazy `Adam`/`AdamW` state materialization, newly activated gradient parameter index, state tensor replacement `id(val)`, or underlying `storage_ptr` / device change): invoke full transactional `InstanceScope.refresh_lease()` immediately!
2. **Atomic Refresh Sequence (`old_lease` Preserved Until Commit):**
   - Retain `old_lease = scope.get_lease(model_id)`.
   - *Step 1 (Re-enumerate):* Traverse raw `module._parameters`, raw `module._buffers`, all `optimizer.param_groups` & `optimizer.state` tensors, and leased runtime objects (`model`, `optimizer`, `scheduler`, `history`, `callbacks`, `task`).
   - *Step 2 (Validate & Stage Candidate `new_lease`):* Perform complete layout (`torch.strided`, non-meta), zero-size/zero-ptr, duplicate, optimizer-bijection, intra-instance storage-alias, and cross-instance collision checks against **all other active leases (`other_id != model_id`)** in `InstanceScope`. Construct `new_lease` holding strong references to the new `tuple[torch.UntypedStorage, ...]` and leased objects.
   - *Step 3 (Commit or Roll Back / `FAILED`):*
     - **Success:** Atomically swap `scope._leases[model_id] = new_lease` under `InstanceScope`'s internal lock, update `_OptimizerOwnershipFingerprint`, and release obsolete `old_lease` storage handles cleanly.
     - **Failure during validation/registration:** **Leave `old_lease` completely intact in `InstanceScope`** (never dropping valid protections!). Whenever post-move rollback or corrupted/aliased runtime state prevents establishing a clean valid `new_lease`, immediately transition `ModelInstance` lifecycle to **`FAILED`** (keeping `.instance.lock` until `close()` and blocking subsequent operations) and raise `UVMConfigError` / `UVMDeviceError`.

---

## 6. Workspace Snapshot Consistency, Concurrency & Cross-Platform Strategy

### 6.1 Checkpoint Generations, `committed_snapshot.json` & Interrupted-Write Recovery

To make checkpoint weights, training history, RNG/sampler continuation streams, and binding metadata strictly atomic as a unit—and prevent readers from ever mixing metadata from epoch $E$ with weights from epoch $E-1$:

1. **Creation of a Checkpoint Generation:**
   - Static creation manifests (`model_config.json`, `architecture_config.json`, `output_schema.json`, optional `labels.json`, `preprocessing_config.json`, `dataset_ref.json`, `training_metadata.json`) are written once at `create()` and never modified mid-training.
   - Each save increments a monotonic integer `generation_id` (`gen_000001`, `gen_000002`, ...) tracked by the writer.
   - The writer creates an isolated staging directory `checkpoints/.tmp_gen_<06d>_<nonce>/` and writes three matched immutable files:
     - `model.pt` (`format_version=3`, embedding `instance_binding` with `"generation_id": N`, all static binding hashes, `"scoped_rng_state": scoped_rng.state_dict()`, and `"sampler_state": sampler.state_dict()` for exact continuation across interruptions),
     - `training_history.json` (history snapshot exact through this epoch),
     - `snapshot_meta.json` (`generation_id`, `epoch`, `global_step`, `checkpoint_sha256`, `history_sha256`, `binding_hashes`, `created_at_utc`).
   - All files in `.tmp_gen_*` are flushed (`os.fsync`). (`evaluation_metrics` is **never** written inside `gen_<N>/`; see Section 6.4.)
2. **Commit Visibility Boundary:**
   - First, `.tmp_gen_<06d>_<nonce>/` is atomically promoted to **strictly write-once immutable** `checkpoints/gen_<06d>/`. Existing committed `gen_*` directories are never modified in place.
   - Second, `committed_snapshot.json` is written via `mkstemp` + `fsync` + `os.replace` pointing solely to promoted committed generation directories (`committed_generation_id`, `last_generation_id`, `last_checkpoint_relpath`, `last_history_relpath`, optional `best_generation_id`, `best_checkpoint_relpath`, `best_metric_name`, `best_metric_value`, `binding_hashes`).
   - Only after `committed_snapshot.json` replaces does generation `N` become visible to readers.
3. **Reader Identification & Self-Validation:**
   - Readers ignore all `.tmp_*` entries, resolve the target `generation_id` from `committed_snapshot.json` (under the atomic `.reader_admission.lock` gate and `.readers/*.gen_<K>.lock` pin protocol below), and open **only** files inside that immutable `checkpoints/gen_<id>/` folder.
   - Readers verify `model.pt["instance_binding"]["generation_id"] == snapshot_meta["generation_id"] == target_generation_id`, verify `checkpoint_sha256` / `history_sha256`, and verify all static binding hashes against creation manifests (`UVMCheckpointError` on any mismatch).
4. **Interrupted-Write & Stale-Lock Recovery:**
   - *Crash before rename to `gen_<N>`:* Only `.tmp_gen_<N>_*` exists; `committed_snapshot.json` still points cleanly to `gen_<N-1>`. Readers ignore `.tmp_*`, and recovery / `Factory.resume()` deletes incomplete `.tmp_*` entries while holding exclusive recovery locks.
   - *Crash after rename to `gen_<N>` but before `committed_snapshot.json` update:* `gen_<N>` sits on disk unreferenced while `committed_snapshot.json` still points cleanly to `gen_<N-1>`. Readers follow `committed_snapshot.json` -> `gen_<N-1>`, and recovery / `Factory.resume()` cleans any unreferenced `gen_<M>` with `M > committed_generation_id` while holding exclusive recovery locks.
   - *Golden Safety Rule:* **A lock timeout NEVER authorizes breaking any lock.** Recovery never releases `.instance.lock` before orphan/temp cleanup finishes, never introduces a gap where a new writer or reader can bypass active recovery or takeover, and coordinates every recovery step under `Level 0` (`.admission_recover.lock` / `.recover_takeover.lock`) + `Level 1` (`.instance.lock`) as defined in Section 6.2(5).

### 6.2 Coordinated Reader/Writer Admission, Takeover-Safe Recovery & Compaction

Plain pre-read/post-read checks of `.instance.lock` fail TOCTOU under concurrency, and clearing a stale recovery/writer lock without holding a continuous mutual-exclusion boundary across takeover and cleanup creates bypass windows. UVM targets complete mutual exclusion across all four lock roles using one unified **4-level lock hierarchy (`Level 0 -> Level 1 -> Level 2 -> Level 3`)** (subject to verification by the deterministic multi-process tests in Section 12).

1. **No Active-Training Pruning & Strict-vs-Snapshot Pin Separation:**
   - During `create()`, `resume()`, `train()`, and `checkpoint()`, active writers operate **strictly append-only** across committed `checkpoints/gen_<N>/` folders and **never** wait for or conflict with `committed_snapshot` snapshot readers.
   - `.readers/` explicitly separates the two reader pin types:
     - **Strict-Reader Pin (`.readers/<pid>_<tid>_<uuid>.strict.gen_<K>.lock`):** Created by `snapshot_policy="require_unlocked"`. Blocks Writer/Compactor admission until the strict reader finishes closing handles and removes its strict pin.
     - **Snapshot-Reader Pin (`.readers/<pid>_<tid>_<uuid>.snapshot.gen_<K>.lock`):** Created by `snapshot_policy="committed_snapshot"`. Allows reading immutable committed generations concurrently with active append-only training; **writers NEVER wait on `.snapshot.*` pins**, while Compactor preserves any `gen_<K>` referenced by an active `.snapshot.gen_<K>.lock`.
2. **Total Lock Hierarchy & Cycle-Free Wait-For Design (`Level 0 -> Level 1 -> Level 2 -> Level 3`):**
   - All workspace operations observe one fixed hierarchy (never inverted):
     - **Level 0 — `.admission_recover.lock`** (`O_CREAT | O_EXCL`, JSON payload `{pid, tid, hostname, acquired_at_utc, nonce, takeover_nonce, purpose="recover"}`), paired during dead-recovery takeover with **`.recover_takeover.lock`** (`O_CREAT | O_EXCL`, JSON `{pid, tid, hostname, acquired_at_utc, takeover_nonce, target_recover_nonce}`): Exclusive recovery control locks held **only** by `recover_locks()` / `resume(..., force_unlock=True)`, anchored by `.recovery_journal.json`.
     - **Level 1 — `.instance.lock`** (`O_CREAT | O_EXCL`, JSON `{pid, tid, hostname, acquired_at_utc, nonce, purpose}` where `purpose` is `"writer_session"`, `"compact"`, `"record_evaluation"`, or `"recovery_cleanup"`): Exclusive workspace lock retained by a writable `ModelInstance` from `create()`/`resume()` until `close()`, transiently by `compact()` / `record_evaluation()`, or held continuously by Recovery throughout cleanup.
     - **Level 2 — `.reader_admission.lock`** (`O_CREAT | O_EXCL`, same metadata JSON): Short-lived admission gate serializing: (a) Reader resolve-and-pin admission (`purpose="reader_resolve_pin"`), (b) Writer admission confirmation (`purpose="writer_admit"`), (c) Compaction pin inspection & unpinned deletions (`purpose="compact"`), and (d) Recovery gate/orphan cleanup (`purpose="recover"`). Never held during heavy `model.pt` deserialization or active training epochs.
     - **Level 3 — `.readers/<pid>_<tid>_<uuid>.<strict|snapshot>.gen_<K>.lock`** (`O_CREAT | O_EXCL`): Per-reader generation pin created under Level 2 and released only after Phase B closes all file handles.
   - **Unified Writer Admission Rule (`create()`, `resume()`, `compact()`, `record_evaluation()`):**
     - **Every** ordinary mutating operation uses the exact same entry sequence:
       1. Acquire `Level 1` (`.instance.lock`, `O_CREAT | O_EXCL`).
       2. **Immediately stat BOTH `.admission_recover.lock` AND `.recover_takeover.lock` (plus `.recovery_journal.json`) non-blockingly!** If **any** of those markers exist, immediately release `.instance.lock` in `finally` (matching `nonce`), perform zero workspace writes, and fail loudly with `UVMCheckpointError("Recovery or recovery takeover in progress")`. (Zero waiting on `Level 0` -> zero lock-order inversion!)
       3. Drain pre-existing `Level 3 (.strict.*)` pins (WITHOUT holding `Level 2`; ignore `.snapshot.*`), confirm zero `.strict.*` under `Level 2` (`purpose="writer_admit"`), and drop `Level 2` (or execute Compactor's scan+delete inside `Level 2`).
     - *Nested internal reentrancy:* Inside an already-locked session, `train()` -> `checkpoint()` and `evaluate(save_record=True)` validate and **reuse `self._writer_lease` (`lock_nonce`)** rather than invoking `O_EXCL` on `Level 1`.
   - **Reader Protocol (`require_unlocked` Strict & `committed_snapshot` Concurrent):**
     - **Phase A — Atomic Admission Gate (~1 ms, inside `try ... finally`):**
       1. Acquire `.reader_admission.lock` (`O_CREAT | O_EXCL`, jittered bounded backoff up to `admission_timeout_seconds`; fails with `UVMCheckpointError` containing holder metadata `{pid, hostname, acquired_at_utc, purpose}`).
       2. Inside `try`:
          - **BOTH `require_unlocked` AND `committed_snapshot` readers MUST stat BOTH `.admission_recover.lock` AND `.recover_takeover.lock` (plus `.recovery_journal.json`) BEFORE resolving `committed_snapshot.json` or creating any reader pin!** If ANY recovery/takeover marker exists, abort immediately with `UVMCheckpointError` (never resolving or pinning during active recovery or takeover; drops `.reader_admission.lock` in `finally` so Recovery is never blocked from acquiring `Level 2`!).
          - Additionally, if `snapshot_policy == "require_unlocked"`, stat `.instance.lock` non-blockingly; if present, fail loudly with `UVMCheckpointError` without creating a strict pin.
          - Read `committed_snapshot.json` and resolve `target_gen = K` (`"best"`, `"last"`, or explicit `int`).
          - Atomically create `.readers/<pid>_<tid>_<uuid>.<strict|snapshot>.gen_<K>.lock` (`O_CREAT | O_EXCL`, `os.fsync`).
       3. In Phase A's `finally`: **delete `.reader_admission.lock` immediately** (and unlink the new pin if any Phase A exception aborts before Phase B).
     - **Phase B — Concurrent Checkpoint Load (Gate is OPEN!):**
       - Multiple simultaneous readers (strict & snapshot) hold distinct Level 3 pins and deserialize `checkpoints/gen_<K>/` in parallel: verify `snapshot_meta.json` exists, deserialize `model.pt` / history / manifests, verify SHA-256 & `instance_binding`, close all file handles, and (`require_unlocked` defense-in-depth) re-verify `.instance.lock`, `.admission_recover.lock`, and `.recover_takeover.lock` do not exist before returning.
       - In Phase B's `finally`: delete `.readers/<pid>_<tid>_<uuid>.<strict|snapshot>.gen_<K>.lock` (checking matching `nonce`).
   - **Exact Zero-TOCTOU Target Scope (`require_unlocked`):** Guarantees mutual exclusion against workspace mutations over `[Phase A lock check -> Phase B handle close prior to .strict.gen_<K>.lock release]` because Writers/Compactors check recovery/takeover markers and drain/confirm zero `.strict.*` pins before mutating files, and Readers check recovery/takeover + `.instance.lock` inside `.reader_admission.lock`. Once `load_for_evaluation()` returns and releases `.strict.gen_<K>.lock`, later writers may lock the workspace afterward without mutating the already-loaded in-memory instance.
3. **Recovery Execution, Process-Start Identity & Crash Transitions (`Level 0 -> Level 1 -> Level 2`):**
   - **Extended Lock-Owner Metadata (`process_start_id`):** Every workspace lockfile embeds `{pid, process_start_id, tid, hostname, acquired_at_utc, nonce, purpose}`, where `process_start_id` captures OS process creation identity when supported (Windows `GetProcessTimes` `lpCreationTime`; Linux `/proc/<pid>/stat` field 22 `starttime` paired with `/proc/sys/kernel/random/boot_id`), or explicit `None` when unsupported by the platform.
   - **Strict Non-Timeout, Non-Uncertain Safety Precondition for Clearing ANY Lock:** Timeouts NEVER prove staleness and NEVER authorize breaking a lock. Unlinking `.instance.lock`, `.admission_recover.lock`, `.recover_takeover.lock`, `.recovery_claim.lock`, `.reader_admission.lock`, or `.readers/*.lock` is permitted **ONLY** when:
     1. Same-host inspection (`lock.hostname == socket.gethostname()`, past creation-flush grace) proves the original owner process no longer exists—either:
        - Kernel confirms `pid` does not exist (`_is_pid_alive(pid) is False`), **OR**
        - `_is_pid_alive(pid) is True` **and** `lock.process_start_id is not None` **and** live `current_start_id` is readable and **strictly differs** (`current_start_id != lock.process_start_id`, proving OS PID recycling!).
        - **Conservative Rule for Uncertain Identity:** Whenever `_is_pid_alive(pid)` is uncertain (`PermissionError`/OS error), **OR** `pid` is alive and `process_start_id` is `None` or unreadable (`PermissionError`), **OR** `pid` is alive with matching `process_start_id` (including a crashed reader thread inside a still-living host process!), ownership is **uncertain / active** and MUST NEVER be treated as stale—recovery refuses loudly with `UVMCheckpointError` even when `force_unlock=True`!
     2. Remote-host lock (`lock.hostname != socket.gethostname()`) with explicit caller `force_unlock=True` attesting external termination of the recorded remote process/container.
   - **Recovery Takeover & Continuous Exclusive Workspace Handoff:**
     1. **Step 1 — Exclusive Recovery Lock (`Level 0`) & Atomic Takeover (`R_nonce`):**
        - Try `os.open(".admission_recover.lock", O_CREAT | O_EXCL, ...)` (`nonce=R_nonce`).
        - If `.admission_recover.lock` already exists: inspect holder (`pid`, `hostname`, `nonce=N1`). **Live local PID protection:** If `_is_pid_alive(pid)` is `True` or uncertain (or remote without `force_unlock=True`), fail immediately with `UVMCheckpointError` (**a competing recovery process can NEVER take over a live recovery operation**!).
        - **Dead-Recovery Takeover Protocol:** Acquire `.recover_takeover.lock` (`O_CREAT | O_EXCL`, `takeover_nonce=T_nonce`, `target_recover_nonce=N1`, `os.fsync`). (If `.recover_takeover.lock` already exists with a live PID -> fail with `UVMCheckpointError`; if `.recover_takeover.lock` itself holds a confirmed-dead PID from an aborted earlier takeover -> serialize via bounded `O_EXCL` `.recovery_claim.lock`, failing loudly on contention, verify dead `target_takeover_nonce` before clearing dead takeover lock.) While holding `.recover_takeover.lock`:
          - Re-verify stale `.admission_recover.lock` (if still present) matches `nonce == N1`, then unlink `.admission_recover.lock` (using `_unlink_if_nonce_matches`).
          - Create replacement `.admission_recover.lock` (`O_CREAT | O_EXCL`, `nonce=R_nonce`, `takeover_nonce=T_nonce`, `os.fsync`).
          - **Re-read and verify** `.admission_recover.lock` on disk contains `nonce == R_nonce` and `takeover_nonce == T_nonce`!
          - **ONLY after verification succeeds**, unlink `.recover_takeover.lock` (matching `T_nonce`)! Thus **at least one of `.recover_takeover.lock` or `.admission_recover.lock` exists at EVERY single instant across takeover**, guaranteeing zero admission window for ordinary writers, compactors, `record_evaluation`, or readers!
     2. **Step 2 — Acquire/Adopt Exclusive Workspace Lock (`Level 1` Before Cleanup):**
        - Under `Level 0` (`.admission_recover.lock`): inspect `.instance.lock`:
          - If absent: create `.instance.lock` (`O_CREAT | O_EXCL`, `purpose="recovery_cleanup"`, `recover_nonce=R_nonce`, `os.fsync`). (If a Writer won `O_EXCL` right beforehand, its PID is live and either sees `.admission_recover.lock`/`.recover_takeover.lock` and rolls back, or Recovery checks `pid_alive` and aborts cleanly without touching anything.)
          - If present: check safety precondition on stale `.instance.lock` (`stale_nonce`). If alive/uncertain -> drop `Level 0` in `finally` and fail loudly with `UVMCheckpointError`. Otherwise atomically `os.replace` `.tmp_instance_lock_<R_nonce>` (`purpose="recovery_cleanup"`, `recover_nonce=R_nonce`, `os.fsync`) onto `.instance.lock` (continuously keeping `.instance.lock` present!).
     3. **Step 3 — Journaled Gate Fence & Idempotent Cleanup (`Level 2`):**
        - Atomically write `.recovery_journal.json` (`mkstemp` + `fsync` + `os.replace`) recording `{recover_nonce: R_nonce, started_at_utc, step: "cleanup_in_progress"}`.
        - Drain live `.readers/*.strict.*` pins (aborting cleanly if active strict pin stays held past timeout); inspect stale `.reader_admission.lock`: verify safety precondition + `nonce` before clearing; acquire `.reader_admission.lock` (`O_CREAT | O_EXCL`, `purpose="recover"`).
        - Inside `try` (holding `Level 0 + 1 + 2`): clear confirmed-dead `.readers/*.lock` pins (verifying `nonce` + safety precondition; **leaving any live-PID reader pin untouched—never breaking on timeout, so if a reader thread died inside a still-living host process, conservative safety keeps `gen_<K>` protected and aborts/skips deletion**), sweep incomplete `.tmp_*`, unreferenced `gen_M > committed_generation_id`, and partial non-`keep_set` compactor debris lacking `snapshot_meta.json`, and verify `committed_snapshot.json` integrity.
        - Delete `.reader_admission.lock` (`Level 2`) in `finally`.
     4. **Step 4 — Journal Completion & Release / Direct Session Handoff:**
        - Remove `.recovery_journal.json`.
        - *Standalone `workspace.recover_locks()`:* Unlink `.instance.lock` (`recover_nonce == R_nonce`), then unlink `.admission_recover.lock` (`nonce == R_nonce`) in `finally`.
        - *Resumed session (`Factory.resume(..., force_unlock=True)`):* Atomically `os.replace` `.instance.lock` (`purpose="writer_session"`, `nonce=session_nonce`), unlink `.admission_recover.lock`, and bind `_WriterLease(session_nonce)` directly onto the returned writable `ModelInstance` (zero unlocked gap!).
   - **Behavior Across All Takeover & Recovery Crash Transitions:**
     - *Crash A (holding `.recover_takeover.lock` BEFORE unlinking stale `.admission_recover.lock`):* Both locks remain blocking writers/readers; subsequent recovery verifies dead PIDs cleanly via `.recovery_claim.lock`, completes takeover, and resumes cleanup.
     - *Crash B (holding `.recover_takeover.lock` AFTER unlinking stale `.admission_recover.lock`, BEFORE creating replacement):* `.recover_takeover.lock` remains continuously present blocking all writers, compactors, `record_evaluation`, and readers; subsequent recovery clears dead takeover and finishes recovery cleanly.
     - *Crash C (AFTER creating replacement `.admission_recover.lock`, BEFORE unlinking `.recover_takeover.lock`):* Both markers remain continuously blocking all ordinary operations; subsequent recovery cleans both and completes cleanup.
     - *Crash D (AFTER unlinking `.recover_takeover.lock`, during Step 2/3 `.instance.lock` adoption or orphan cleanup):* Dead `.admission_recover.lock` + `.instance.lock` (`recovery_cleanup`) + `.recovery_journal.json` keep writers/readers blocked and let next recovery resume Step 1–4 idempotently.

### 6.3 Crash Durability, Filesystem Boundaries & Windows/Linux Portability

- **Atomic Visibility vs. Storage Durability Boundary:** All temp files are flushed with `os.fsync(fd)` prior to atomic `os.replace` (metadata pointer swaps). Atomic visibility guarantees *consistency* (never half-written files or cross-epoch mismatch), while true power-loss media durability of directory entries varies across host storage stacks (Linux POSIX directories vs. Windows NTFS write-back cache / parent directory flushing).
- **Local NTFS & POSIX Atomicity:** `os.O_CREAT | os.O_EXCL` for `.admission_recover.lock`, `.recover_takeover.lock`, `.recovery_claim.lock`, `.instance.lock`, `.reader_admission.lock`, and `.readers/*`, as well as same-volume `os.replace`, are atomic on local NTFS (Windows) and local POSIX filesystems (Linux). Legacy NFS/SMB network mounts remain unsupported.
- **Windows File-Handle & Sharing Semantics (`WinError 5` / `WinError 32`):** Committed `checkpoints/gen_<N>/` folders are write-once immutable, writers never replace an in-use `.pt` file, readers close all `.pt`/`.json` handles before deleting `.readers/*.gen_<K>.lock`, and Compactor never attempts `rmtree(gen_P)` while any `.gen_<P>.lock` exists. Transient `PermissionError` from OS/AV scanners on lockfile `os.replace`/`os.unlink` uses bounded retry (`_atomic_replace_with_retry`, `_unlink_with_retry`), and stale inspection respects a brief creation-flush grace before reading empty lockfiles.
- **Path Length & Case-Insensitivity:** Lowercase `[a-z0-9_]` `model_id` slugs avoid Windows/Linux case-collision issues and keep short relative paths well below Windows `MAX_PATH`.

### 6.4 Immutable Evaluation Persistence (`evaluations/`)

`evaluate()` **never mutates `checkpoints/gen_<N>/`** (even when evaluating a historical generation), keeping every committed generation directory write-once immutable forever:

- **Collision-Safe Evaluation Record IDs (Full UUID):** Each persisted evaluation record generates a full-128-bit UUID identifier `eval_<YYYYMMDDTHHMMSSZ>_<pid>_<uuid4().hex>` (`eval_id`, 32-char hex suffix).
- **Non-Overwriting Record Publication & Collision Retry:** Staging writes via `os.O_CREAT | os.O_EXCL` to `evaluations/.tmp_eval_<eval_id>.json` (`os.fsync`), then promotes to `evaluations/<eval_id>.json` **without ever overwriting an existing record**:
  - Attempts non-clobbering atomic link/creation (`os.link(tmp_path, final_path)` + unlink `tmp_path`, or under active `_WriterLease` on `.instance.lock` verifies `not final_path.exists()` before promotion; never blindly calling `os.replace` onto a potentially existing `<eval_id>.json`).
  - If `FileExistsError` / collision is detected on `tmp_path` or `final_path`, cleans the temp file, regenerates a fresh `uuid4().hex` `eval_id`, and retries up to a bounded limit (`max_attempts=3`), failing loudly with `UVMCheckpointError` if collision persists.
- **Atomic `latest_evaluation.json` Update:** Updates `evaluations/latest_evaluation.json` via `mkstemp` in `evaluations/` + `os.fsync` + `os.replace`, referencing `<eval_id>.json`, `checkpoint_generation_id`, `checkpoint_sha256`, `dataset_ref`, `evaluation_config`, and `metrics`.
- **In-Memory Default vs. Owned/Transient Writer Recording:** `evaluate(dataloader, save_record=False)` performs zero disk writes. `inst.evaluate(dataloader, save_record=True)` on a writable `ModelInstance` reuses `self._writer_lease` without reacquiring `.instance.lock`. Calling `evaluate(..., save_record=True)` on a read-only `load_for_evaluation()` instance raises `UVMConfigError`; persisted recording for unlocked workspaces goes through `factory.record_evaluation(...)` using `_acquire_writer_admission(purpose="record_evaluation")`. (Both require a schema-compatible task for non-classification models; see Section 7.)

---

## 7. Generic Task Compatibility, Canonical Hashing & Class-Independent Contract

The instance layer **does not require every model to have classes** and contains **zero detection-specific assumptions** (no bounding-box, anchor, or NMS fields):

1. **Deeply Immutable Specifications & Non-Self-Referential `OutputSchema` Hashing (`uvm/core/schema.py`, `uvm/core/specs.py`):**
   - Every spec dataclass (`ClassVocabulary`, `OutputSchema`, `ModelSpec`, `DatasetReference`, `PreprocessingSpec`, `TrainingSpec`, `BindingHashes`) is frozen (`@dataclass(frozen=True)`) and performs **recursive defensive freezing**: nested `Mapping` objects are deep-copied into `types.MappingProxyType`, and ordered sequences (`fields`, `ClassVocabulary.classes`, tuples) are copied into immutable `tuple`s.
   - **Preventing Arbitrary Caller Hash Injection:** `schema_hash` on `OutputSchema` is **strictly derived and non-injectable** (`schema_hash: str = field(init=False)` computed inside `__post_init__`; constructors reject arbitrary hash overrides, and `OutputSchema.from_dict()` validates `saved["schema_hash"] == recomputed.schema_hash`, raising `UVMConfigError` on mismatch).
   - **Non-Self-Referential Hash Payload (`schema_hash` Excluded):** Canonical hash computation builds an explicit JSON-serializable payload containing **only**:
     1. `"schema_version"` (`int`, default `1`)
     2. `"task_type"` (normalized non-empty lowercase/stripped `str`)
     3. `"output_kind"` (`"categorical" | "spatial_dense" | "structured" | "scalar_regression"`)
     4. `"fields"` (`list[str]` preserving exact declared tuple order)
     5. `"units"` (`dict[str, str] | None`, sorted keys or `None`)
     *(Explicitly excluding `"schema_hash"` itself from its own hash input!)*
   - **Recursive Normalization & Value Rejection:** Mirrors and extends `uvm/core/reproducibility.py` (`_serialize_config_value` + `compute_experiment_config_hash`): recursively converts `MappingProxyType` / `Mapping` -> key-sorted `dict`, `tuple`/`list` -> order-preserved `list`, rejects non-string mapping keys, rejects `NaN`, `+Inf`, and `-Inf` (`allow_nan=False`), and rejects unsupported non-JSON objects (`UVMConfigError`). Serialized via `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)` -> UTF-8 SHA-256 hex digest.
2. **Complete `OutputSchema` Compatibility & Class-Independent Evaluation Contract:**
   - **Caller-Supplied `TrainableTaskProtocol`:** Before `create()`, `resume()`, `load_for_evaluation()`, or `record_evaluation()` starts training or evaluation, `ModelInstanceFactory` validates the task against the saved/spec `OutputSchema` (`schema_version`, `task_type`, `output_kind`, ordered `fields`, `units`, and derived `schema_hash`, plus `ClassVocabulary` when class-based). Any mismatch raises `UVMConfigError` upfront.
   - **Strict Classification Legacy Fallback (`LegacyClassificationTask` in `uvm/evaluation/tasks.py`):** When `task is None` and `output_schema.task_type == "classification"`, `LegacyClassificationTask` validates explicitly that `OutputSchema` matches its supported legacy categorical logits contract (`schema_version == 1`, `task_type == "classification"`, `output_kind == "categorical"`, `fields == ("logits",)`, empty/`None` `units`, matching `schema_hash`); incompatible classification schemas raise `UVMConfigError`.
   - **Class-Independent / Non-Classification Evaluation Contract (`task_type != "classification"` or `vocabulary=None`):**
     1. *Read-only forward inspection:* `load_for_evaluation(..., task=None)` succeeds for read-only inspection (`instance.model(x)`, parameter/manifest verification, downstream export prep).
     2. *In-memory evaluation requires compatible task:* Calling `instance.evaluate(...)` without a compatible `task` raises `UVMConfigError`.
     3. *Persisted evaluation ALSO requires compatible task:* Calling `factory.record_evaluation(..., task=None)` or `instance.evaluate(..., save_record=True)` on any class-independent or non-classification model without a compatible `TrainableTaskProtocol` fails loudly with `UVMConfigError`.
     4. *Unknown tasks:* Unknown/unregistered `task_type` values **never** receive implicit evaluation adapters or default loss/metric behavior.
   - **Zero Code Deserialization Preserved:** UVM never pickles or dynamically imports arbitrary Python task classes from `.pt` or `.json`.
3. **Optional `ClassVocabulary` & Auxiliary Specs:** `vocabulary: ClassVocabulary | None = None` writes `labels.json` when present (order-sensitive `vocab_hash`) and omits it (`vocab_hash = None`) for class-independent models while enforcing complete `OutputSchema` checks.

---

## 8. RNG Continuity, Execution Integration & Device Transfer Strategy

### 8.1 `ScopedRNGContext` Execution Integration, Continuity & Flags

```python
# uvm/core/reproducibility.py
class ScopedRNGContext:
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...
```

1. **How Trainer & Tasks Access Instance-Scoped Generators:**
   - `ModelInstance` owns `self.rng: ScopedRNGContext` and binds `sampler` (`DeterministicEpochSampler`) to `self.rng.seed`.
   - Tasks implementing an optional `bind_rng_context(rng: ScopedRNGContext) -> None` method (extending `TrainableTaskProtocol` additively so existing tasks stay backward-compatible) receive the instance's `ScopedRNGContext` automatically on `create()` and `resume()`, enabling `task.train_step()` and `task.evaluate()` to draw from `rng.torch_generator(device)`, `rng.python_rng`, and `rng.numpy_rng`.
   - Built-in stochastic entry points receive generators explicitly: `uvm.layers.init.*(..., generator=rng.torch_generator(device))` during module initialization, `DeterministicEpochSampler` during batch index shuffling, and any UVM stochastic layers/helpers supporting `generator=`.
   - **When Tasks Call Global Random Functions:** Any task, third-party transform, or DataLoader worker calling process-global RNGs (`random.*`, `np.random.*`, `torch.rand*()` without `generator=`) operates **outside** `ScopedRNGContext` isolation. Such calls are **not thread-isolated** across concurrent instances in one process and require separate worker OS processes for strict concurrency reproducibility.
2. **State Persistence & Flag Behavior (`state_dict` / `load_state_dict`, `resume()`):**
   - `ScopedRNGContext.state_dict()` captures: `scoped_rng_version = 1`, `seed`, `device`, `torch_cpu_state` (`ByteTensor`), `torch_cuda_state` (`ByteTensor` + `cuda_device_index` when active on CUDA), `python_random_state`, and `numpy_bitgen_state` (`PCG64`). Every committed `checkpoints/gen_<N>/model.pt` embeds `"scoped_rng_state"` and `"sampler_state"`, restored on `ModelInstanceFactory.resume()`.
   - **Exact Behavior of Resume RNG Flags:**
     - `require_exact_device_rng: bool = False` (governs `ScopedRNGContext` cross-device continuation):
       - *Same device (`CPU -> CPU`, `CUDA:k -> CUDA:k` with matching saved CUDA state):* Restores `torch_cpu_state` and `torch_cuda_state` directly.
       - *Cross-device (`CUDA -> CPU`, or `CPU -> CUDA` without saved CUDA state on target):* When `False`, restores CPU/Python/NumPy/`DeterministicEpochSampler` states and cleanly rebinds/re-seeds the target CUDA generator deterministically without claiming cross-device draw equivalence; when `True`, raises **`UVMCheckpointError`** rather than crossing hardware RNG boundaries.
     - `restore_global_rng: bool = False` (maps directly to `load_checkpoint(..., restore_rng=restore_global_rng)` in `uvm/training/checkpoint.py`):
       - When `False` (default): process-global `random`/`np.random`/`torch` states are untouched (`ScopedRNGContext` restoration only).
       - When `True`: invokes `uvm.core.reproducibility.set_rng_state(payload["rng_state"], allow_partial_cuda_restore=allow_partial_cuda_rng_restore)`. Explicitly documented as **non-thread-isolated** (mutates process-global RNG state!).
     - `allow_partial_cuda_rng_restore: bool = False` (passed only to legacy `set_rng_state(..., allow_partial_cuda_restore=...)` when `restore_global_rng=True` in `uvm/core/reproducibility.py`): when global checkpoint `"rng_state"` includes `"torch_cuda_rng_state_all"` and CUDA is unavailable or GPU count mismatches, `False` raises `UVMDeviceError`, whereas `True` restores global Python/NumPy/CPU states only.

### 8.2 Verified Device-Transfer Contracts & Failure Rollback Strategy

Inspection of existing UVM source code confirms how custom UVM modules and optimizers actually transfer tensors (differing from standard PyTorch assumptions):

- **`UVMParameter.to()` (`uvm/core/parameter.py:135-170`):** Preserves the **`UVMParameter` Python object identity (`return self`)** and mutates `self._data = moved` (`self._data.detach().to(...)`), allocating a **new `torch.Tensor` and new `UntypedStorage`** whenever `(device, dtype)` changes (returning `self` unchanged on matching `(device, dtype)`).
- **`UVMModule.to()` (`uvm/core/module.py:241-274`):** Iterates child modules: calls `param.to(...)` (preserving `UVMParameter` object identity) and executes `module._buffers[buf_name] = buf.detach().to(...)`—**replacing both `torch.Tensor` object identity (`id(buf)`) and `UntypedStorage`** on device/dtype changes! `UVMModule.to()` has **no internal rollback** on mid-transfer CUDA OOM (`UVMDeviceError`), leaving earlier parameters/buffers on `target`.
- **`Optimizer.param_groups` & `Optimizer.to()` (`uvm/training/optimizers.py:121-165, 209-222`):** Because `Optimizer` holds references to the `UVMParameter` wrapper objects in `self.param_groups[g]["params"]` and `self.params`, `UVMModule.to()` **preserves optimizer parameter-group references cleanly** (`id(param)` unchanged). `Optimizer.to()` executes `param_state[key] = val.detach().to(device=target).clone()` for tensor entries in `self.state[idx]`, **replacing both state `torch.Tensor` object identity and `UntypedStorage`** (likewise without internal rollback on partial OOM).

Because multi-tensor transfers across `UVMModule.to()` and `Optimizer.to()` are **non-atomic**, `ModelInstance.to(device)` implements:

1. **Pre-flight Device & Layout Validation:** Resolve `target = resolve_device(device)`; traverse raw `_parameters`, raw `_buffers` (BatchNorm running stats), and `optimizer.state` tensors (rejecting unsupported layouts `layout != torch.strided` or `is_meta` upfront with `UVMConfigError` before moving any tensor); return no-op if already uniformly on `target`.
2. **Staged Move, Transactional Lease Refresh & Rollback:**
   - Capture uniform `source_device` (`UVMDeviceError` if pre-move tensors are split).
   - Call `self.model.to(target)` followed by `self.optimizer.to(target)`, then execute **transactional `self._refresh_ownership_lease()` (Section 5.3)** to verify preserved `UVMParameter` identity + optimizer references and register the new target parameter/buffer/state storages (preserving `old_lease` if validation fails -> `FAILED`).
   - If `UVMDeviceError` / `RuntimeError` occurs mid-transfer:
     - **Step A:** `empty_cuda_cache()` (when CUDA involved) + rollback `self.model.to(source_device)` and `self.optimizer.to(source_device)`.
     - **Step B:** Verify all three groups (raw `_parameters`, raw `_buffers`, `optimizer.state` tensors) match `normalize_device(source_device)` and execute `self._refresh_ownership_lease()` cleanly; if uniform recovery succeeds -> raise `UVMDeviceError(..., recovered_to=source_device)`. If rollback fails, devices stay split, or lease restoration fails -> transition to **`FAILED`** (retaining `.instance.lock` until `close()`) and raise `UVMDeviceError`.

---

## 9. API & Interface Contracts

```python
# uvm/instances/__init__.py (Design Proposal — NOT YET IMPLEMENTED)
class ModelInstanceFactory:
    def __init__(
        self,
        *,
        workspace_root: str | Path = "trained_models",
        builder_registry: ModelBuilderRegistry | None = None,
        instance_scope: InstanceScope | None = None,
    ) -> None: ...

    def create(
        self,
        spec: ModelSpec,
        *,
        task: TrainableTaskProtocol,
        device: str | torch.device | None = None,
    ) -> ModelInstance: ...

    def resume(
        self,
        model_id: str,
        *,
        task: TrainableTaskProtocol,
        selector: str = "last",  # "last" | "best" | explicit generation_id (int)
        device: str | torch.device | None = None,
        restore_global_rng: bool = False,
        allow_partial_cuda_rng_restore: bool = False,
        require_exact_device_rng: bool = False,
        force_unlock: bool = False,
    ) -> ModelInstance: ...

    def load_for_evaluation(
        self,
        model_id: str,
        *,
        selector: str | int = "best",  # "best" | "last" | explicit generation_id (int)
        device: str | torch.device | None = None,
        snapshot_policy: str = "require_unlocked",  # "require_unlocked" | "committed_snapshot"
        task: TrainableTaskProtocol | None = None,
    ) -> ModelInstance: ...

    def record_evaluation(
        self,
        model_id_or_instance: str | ModelInstance,
        dataloader: Iterable[Any],
        *,
        selector: str | int = "best",
        device: str | torch.device | None = None,
        task: TrainableTaskProtocol | None = None,
    ) -> TaskEvalResult: ...
```

**Explicit Task Reconstruction, Schema & Evaluation Compatibility Policy:**
- UVM **never pickles or deserializes arbitrary Python `TrainableTaskProtocol` code** from checkpoints or JSON manifests (zero untrusted code execution / fragile class-path binding).
- **Complete Schema Compatibility (`create()`, `resume()`, `load_for_evaluation()`, `record_evaluation()`):**
  - If `task is not None`, `ModelInstanceFactory` binds `task` in `self._instance_scope` and validates compatibility against all derived/saved `OutputSchema` attributes (`schema_version`, `task_type`, `output_kind`, ordered `fields`, `units`, and non-self-referential canonical `schema_hash`, rejecting caller-injected mismatches) **before** initialization, training, or evaluation begins (`UVMConfigError` on mismatch).
  - If `task is None` and `output_schema.task_type == "classification"`: instantiates `LegacyClassificationTask` (extracted cleanly from `uvm/training/trainer.py` into `uvm/evaluation/tasks.py`) **only after verifying full schema compatibility** (`schema_version == 1`, `task_type == "classification"`, `output_kind == "categorical"`, `fields == ("logits",)`, empty/`None` `units`, and derived `schema_hash`, plus `ClassVocabulary` parity when present); raises `UVMConfigError` on any unsupported classification schema.
  - If `task is None` and `output_schema.task_type != "classification"` (class-independent or unknown task):
    - `load_for_evaluation(..., task=None)` succeeds **strictly for read-only forward inspection** (`instance.model(x)`, manifest/parameter checks, export prep).
    - **Both** `instance.evaluate(...)` **and** `factory.record_evaluation(..., task=None)` fail loudly with `UVMConfigError`; unknown/non-classification tasks never receive implicit evaluation behavior.

Key `ModelInstance` & `InstanceWorkspace` operations (Explicit Session-Scoped Writer Contract):
- **Writable Session Ownership (`create()` / `resume()` -> `close()`):** Holds `_WriterLease` (`.instance.lock`, `O_CREAT | O_EXCL`) continuously from creation/resumption until `close()` (or `__exit__()`). Any second process or concurrent factory call attempting `create()`, `resume()`, `compact()`, or `record_evaluation()` fails immediately with `UVMCheckpointError`.
- `train(train_loader, epochs, *, val_loader=None, sampler=None) -> TrainingHistory`: Validates `INITIALIZED`/`PAUSED` state and active `self._writer_lease`, binds `self.rng` to `task` (if supported via `bind_rng_context`), runs training (`TRAINING`), checks the fast `_OptimizerOwnershipFingerprint` after each `optimizer.step()` (triggering full `self._refresh_ownership_lease()` only on lazy state materialization or storage/device change, skipping steady-state no-change steps), invokes internal `self.checkpoint(...)` reusing `self._writer_lease`, and finishes in `PAUSED`. Fails loudly (`UVMConfigError`) in `FAILED` or `CLOSED`.
- `checkpoint(*, epoch: int, is_best: bool = False) -> int`: Validates writable non-`FAILED`/`CLOSED` state and reuses `self._writer_lease` (`lock_nonce` verified against `workspace`) to write matched `model.pt` (including `scoped_rng_state` + `sampler_state`), `training_history.json`, and `snapshot_meta.json` into strictly write-once `checkpoints/gen_<N>/`.
- `evaluate(dataloader, *, save_record: bool = False) -> TaskEvalResult`: Requires a compatible `task`, evaluates under `eval()` + `no_grad()`, never touching `checkpoints/gen_<N>/`. `save_record=False` runs in memory on any non-`FAILED`/`CLOSED` instance; `save_record=True` reuses `self._writer_lease` on writable instances (writing collision-safe full-UUID `evaluations/<eval_id>.json` without overwrite + atomic `latest_evaluation.json`) and raises `UVMConfigError` on read-only instances (directing callers to `factory.record_evaluation(...)`).
- `to(device: str | torch.device | None) -> ModelInstance`: Pre-flight layout check + staged transfer preserving `UVMParameter`/optimizer references + transactional `refresh_lease()` + 3-group rollback verification; transitions `-> FAILED` on unrecoverable split-device/lease failure while retaining `.instance.lock` until `close()`.
- `close() -> None` (and `__enter__` / `__exit__`): Idempotently releases `InstanceScope` leases and `.instance.lock` (even from `FAILED`), setting lifecycle `-> CLOSED` so another process can safely `resume()`. Subsequent operations on `CLOSED` fail with `UVMConfigError`.
- `workspace.recover_locks(force_unlock: bool = False) -> None`: Executes Section 6.2(3) `Level 0` (`.admission_recover.lock` / `.recover_takeover.lock`) -> `Level 1` (`"recovery_cleanup"`) -> `Level 2` journaled recovery under the strict `process_start_id` / conservative uncertainty safety precondition.

---

## 10. Data-Flow & Dependency Diagrams

### 10.1 Strict Package DAG Integration (Verified Against `main @ 083e3f3`)

Inspection of actual imports in `uvm/` confirms that `uvm.training` (`trainer.py`, `__init__.py`) already imports `uvm.evaluation` (`evaluate_classifier`) and `uvm.layers` (`CrossEntropyLoss`), while `uvm.evaluation` (`evaluator.py`) imports `uvm.layers` and `uvm.core`—and **never imports `uvm.training`**. Extracting existing private `_LegacyClassificationTask` from `uvm/training/trainer.py` into **`uvm/evaluation/tasks.py`** preserves a strictly acyclic DAG with zero circular imports between `uvm.training`, `uvm.evaluation`, and `uvm.instances`:

```mermaid
flowchart TD
    INST["uvm.instances (Factory, Catalog, Workspace, ModelInstance)"] --> ARCH["uvm.architectures"]
    INST --> TRAIN["uvm.training"]
    INST --> EVAL["uvm.evaluation (includes LegacyClassificationTask in tasks.py)"]
    INST --> CORE["uvm.core (identity, schema, specs, contracts, device, sampling, reproducibility, exceptions)"]

    TRAIN --> EVAL
    TRAIN --> LAYERS["uvm.layers (includes optional generator= init & losses)"]
    TRAIN --> CORE
    EVAL --> LAYERS
    EVAL --> CORE
    ARCH --> LAYERS
    ARCH --> CORE
    LAYERS --> OPS["uvm.ops"]
    LAYERS --> CORE
    OPS --> CORE
    DATA["uvm.data"] --> CORE
```

*Lower packages never import `uvm.instances`; `uvm.evaluation` never imports `uvm.training`; and `uvm.core` never imports higher modules.*

### 10.2 Committed Snapshot & Resume Binding Verification

```mermaid
sequenceDiagram
    participant Caller
    participant Factory as "ModelInstanceFactory"
    participant WS as "InstanceWorkspace (trained_models/<id>)"
    participant Inst as "ModelInstance"

    Caller->>Factory: "create(spec, task=task, device='cpu')"
    Factory->>WS: "validate full OutputSchema + O_EXCL .instance.lock -> verify no .admission_recover/.recover_takeover -> drain .strict.*"
    Factory-->>Caller: "inst (lifecycle=INITIALIZED, holds _WriterLease)"
    Caller->>Inst: "inst.train(loader, epochs=3)"
    Note over Inst,WS: "post-step refresh_lease() for lazy optimizer state; internal checkpoint() reuses _WriterLease -> gen_<N>/ (weights+RNG+sampler)"
    Caller->>Inst: "inst.evaluate(val_loader, save_record=True) (reuses _WriterLease -> evaluations/<eval_id>.json)"
    Caller->>Inst: "inst.close() -> release _WriterLease (.instance.lock) & InstanceScope leases -> lifecycle=CLOSED"

    Caller->>Factory: "load_for_evaluation(model_id, selector='best', snapshot_policy='require_unlocked', task=task)"
    Factory->>WS: "acquire .reader_admission.lock -> assert no .instance/.admission_recover/.recover_takeover -> pin .strict.gen_K.lock -> drop gate"
    Factory->>WS: "verify full OutputSchema, snapshot_meta, model.pt, sha256 & binding -> close handles -> re-check locks -> release pin"
    Factory-->>Caller: "read-only instance (_WriterLease=None) + schema-validated task (or UVMCheckpointError / UVMConfigError)"
```

---

## 11. Concrete Coexistence Scenario (Class-Based + Class-Independent Models)

Notice this scenario demonstrates three independent detection/vision projects (via abstract `TrainableTaskProtocol` stubs, leaving detection heads to **UVM Vision v0.1**) plus clean compatibility with class-independent tasks:

1. **PPE Detector (`uvm_det_ppe_detector_20261207_214500_11aa22bb`)**
   - Architecture: `UVMBackbone` preset `"small"`, input `(3, 512, 512)`
   - `OutputSchema`: `task_type="detection"`, `output_kind="structured"` + `ClassVocabulary(("helmet", "vest", "goggles", "gloves"))` (`vocab_hash="h_ppe..."`)
   - Optimizer/Scheduler: `AdamW(lr=1e-3, wd=0.05)` + `WarmupLRScheduler(warmup_steps=5, after_scheduler="cosine", total_steps=50)`
   - Isolated artifacts under `trained_models/uvm_det_ppe_detector_.../` with per-instance `ScopedRNGContext(seed=101)`.

2. **Seatbelt Detector (`uvm_det_seatbelt_detector_20261207_214501_33cc44dd`)**
   - Architecture: `UVMBackbone` preset `"nano"`, input `(3, 384, 384)`
   - `OutputSchema`: `task_type="detection"` + `ClassVocabulary(("seatbelt_fastened", "no_seatbelt"))` (`vocab_hash="h_belt..."`)
   - Optimizer/Scheduler: `SGD(lr=0.02, momentum=0.9, nesterov=True)` + `StepLR(step_size=10, gamma=0.5)`
   - Isolated artifacts under `trained_models/uvm_det_seatbelt_detector_.../` with `seed=202`.

3. **Insulation Pipe Detector (`uvm_det_pipe_insulation_20261207_214502_55ee66ff`)** *(and optional companion class-independent `pipe_wall_thickness` regression instance with `vocabulary=None`)*
   - Architecture: Same `UVMBackbone` preset `"small"`, input `(3, 512, 512)` as PPE, and also 4 classes `("intact_insulation", "damaged_cladding", "exposed_pipe", "moisture_stain")` (`vocab_hash="h_pipe..."` != `"h_ppe..."`).
   - Optimizer/Scheduler: `AdamW(lr=5e-4, wd=0.01)` + `WarmupLRScheduler(warmup_steps=3, after_scheduler="linear", after_total_iters=30)`.
   - Class-independent sibling check: A thermal anomaly / thickness estimator configured with `vocabulary=None` and `OutputSchema(task_type="regression", output_kind="scalar_regression", fields=("wall_mm",), units={"wall_mm": "mm"})` initializes, trains, checkpoints, and reloads cleanly with **no** `labels.json` required.

### Isolation Properties Verified
- **Zero Cross-Load Mistakes:** Attempting to resume Insulation Pipe with PPE's committed snapshot (`gen_<K>/model.pt`) raises `UVMCheckpointError` (`model_id`, `vocab_hash`, and `dataset_ref_hash` mismatch) even though backbone preset, input shape, optimizer class, and class count match.
- **Zero Shared Optimizer/Callback/RNG Bleed:** Each model maintains separate parameter buffers, optimizer defaults, `TrainingHistory`, and `ScopedRNGContext` generators; interleaved epochs leave all other instances' telemetry and checkpoints unchanged.

---

## 12. Error Handling, Validation & Testing Strategy

Concurrency correctness is **not proven by design review alone**; the actual implementation must pass all deterministic multi-process barrier/fault-injection integration suites and unit tests below:

| Category | Test Focus (Deterministic Multi-Process / Fault-Injection Preferred) |
| :--- | :--- |
| **Schema, Hashing & Class-Independent Contract (`unit`)** | `OutputSchema` non-self-referential hash (excluding `schema_hash` itself), identical hash across equivalent dict key orderings, caller hash injection rejected (`UVMConfigError`), recursive `MappingProxyType` / `tuple` freezing & JSON normalization, `NaN`/`+Inf`/`-Inf` & unsupported value rejection; positive & negative 5-attribute compatibility tests; `LegacyClassificationTask` strict schema checks; class-independent `load_for_evaluation(task=None)` forward inspection allowed while BOTH `evaluate()` and `record_evaluation()` require compatible task (`UVMConfigError`), with zero implicit fallback for unknown tasks. |
| **Ownership, Fingerprint Refresh & Storage (`unit`)** | Non-deduplicated raw `_parameters`, `_buffers` (BatchNorm stats), `_modules`, `optimizer.param_groups`/`optimizer.state` 5-point checks; `_OptimizerOwnershipFingerprint` lazy `Adam`/`AdamW` step-1 materialization refresh vs. zero unnecessary full refresh on steady-state steps $2..N$; storage-replacement refresh; failed refresh preserving `old_lease` / marking `FAILED`; unsupported layout (`sparse_*`/`meta`) rejection; explicit shared vs. separate `instance_scope` factories. |
| **RNG Execution Integration & Continuity (`unit`/`device`)** | `ScopedRNGContext.state_dict`/`load_state_dict` + `DeterministicEpochSampler` continuation vs. reseeding; task `bind_rng_context` integration; interleaved multi-model RNG streams; interrupted mid-training + `resume()` continuity; explicit checks for `require_exact_device_rng`, `restore_global_rng`, and `allow_partial_cuda_rng_restore` (`CPU<->CUDA`), plus documentation/check that global RNG calls remain non-thread-isolated. |
| **Writer Lock & Collision-Safe Evaluation Records (`integration`)** | Session-scoped `_WriterLease` (`create`/`resume` -> `train` -> multiple internal `checkpoint()` calls without nested-`O_EXCL` deadlock); `close()` -> cross-process `resume()`; second competing writer rejection (`UVMCheckpointError`); full-UUID `eval_<ts>_<pid>_<uuid4_hex32>.json` non-overwriting publication (`FileExistsError` retry -> zero clobber) & atomic `latest_evaluation.json`; operations on `FAILED`/`CLOSED` rejected (`UVMConfigError`). |
| **Deterministic Multi-Process Recovery, Takeover & Identity (`integration`)** | Synchronized barrier / fault-injection tests for: (1) reader/writer admission across `.recover_takeover.lock` transitions; (2) new writer attempting admission during active recovery; (3) simultaneous recovery attempts (`UVMCheckpointError`) & refusal to steal live recovery lock; (4) recovery crashes at every takeover transition and `.recovery_journal.json`; (5) `process_start_id` PID-reuse detection vs. conservative refusal whenever lock identity is uncertain or `PermissionError` occurs; (6) dead-thread-in-live-host refusal; (7) reader before/after compaction gate & compactor paused between resolve and pin. |
| **Verified Device Transfer & Rollback (`integration`/`device`)** | Explicit tests for actual UVM transfer contracts: `UVMParameter` object identity preservation across `to()`, `Optimizer.param_groups` reference preservation across `to()`, `module._buffers` & `optimizer.state` tensor identity + storage replacement, partial-transfer OOM rollback verification across parameters/buffers/state, transactional lease restoration, and 3-model coexistence (`PPE` + `Seatbelt` + `Pipe` + regressor, `@pytest.mark.cuda` when CUDA available). |

---

## 13. Backward Compatibility, Sub-Milestones & Owner Decisions

### 13.1 Backward Compatibility
- All existing APIs (`UVMMnistCNN`, `UVMBackbone`, `build_backbone`, `train_one_epoch`, `Trainer`, `Optimizer`, `LRScheduler`, `WarmupLRScheduler`, `save_checkpoint`, `load_checkpoint`, `save_independent_model`) remain unchanged and backward-compatible.
- `load_checkpoint(..., expected_instance_binding=...)` defaults to `None`: legacy `v1`, `v2`, and non-instance `v3` checkpoints (lacking `"instance_binding"`) continue to load cleanly with zero regression when `expected_instance_binding is None`. Conversely, `ModelInstanceFactory` always passes non-None `expected_instance_binding` and fails loudly with `UVMCheckpointError` if a `v1`/`v2` checkpoint or a `v3` checkpoint without `"instance_binding"` is supplied to an instance workspace.
- Existing `uvm.layers.init` calls without `generator=` keep identical default behavior.

### 13.2 Proposed Implementation Sequence & Measurable Acceptance Criteria (Pending Owner Approval)
1. **IMI-1 (`uvm/core` + `uvm/layers/init.py` + `uvm/evaluation/tasks.py` + `checkpoint.py`):** Implement recursively immutable `ClassVocabulary` + `OutputSchema` (`uvm/core/schema.py`, non-self-referential canonical finite hashing rejecting injected hashes), defensive-copy `ModelSpec`/`DatasetReference`/`PreprocessingSpec` (`uvm/core/specs.py`), `ScopedRNGContext` (`state_dict`/`load_state_dict`) + `DeterministicEpochSampler` state persistence, optional `generator=` in `uvm/layers/init.py`, `LegacyClassificationTask` extracted cleanly into `uvm/evaluation/tasks.py`, and optional `instance_binding` + scoped RNG/sampler validation in `uvm/training/checkpoint.py`.
   - *Acceptance Criteria:* Unit tests pass for nested-dict mutation immunity, non-self-referential hash equality, caller hash-injection rejection, `NaN`/`Inf` rejection (`UVMConfigError`), complete 5-attribute schema compatibility positive/negative matrix (`LegacyClassificationTask` rejecting incompatible custom schemas), exact `ScopedRNGContext` continuation (matching uninterrupted run), cross-device `require_exact_device_rng` / `restore_global_rng` / `allow_partial_cuda_rng_restore` checks, legacy `v1`/`v2`/non-instance `v3` backward-compatibility tests, zero circular imports across `uvm.*`, and clean `ruff` + strict `mypy`.
2. **IMI-2 (`uvm/instances` Registry, Workspace, Recovery Takeover, Admission Gate & Compaction):** Implement `ModelBuilderRegistry`, `WorkspaceCatalog`, and `InstanceWorkspace` (`Level 0..3`: `.admission_recover.lock`, `.recover_takeover.lock`, `.recovery_claim.lock`, `.recovery_journal.json`, `.instance.lock` + `_WriterLease`, `.reader_admission.lock`, `.readers/*.<strict|snapshot>.gen_<K>.lock`, OS `process_start_id` identity + conservative uncertainty refusal, unified writer/reader recovery/takeover gate checks across `create`/`resume`/`compact`/`record_evaluation`, append-only `checkpoints/gen_<N>/`, full-UUID non-overwriting `evaluations/<eval_id>.json` + atomic `latest_evaluation.json`, and Windows/Linux retry-safe replace/unlink).
   - *Acceptance Criteria:* Deterministic multi-process barrier/fault-injection tests pass all recovery takeover interleavings (`Crash A–D`, simultaneous takeover, writer/reader bypass attempts), PID-reuse vs. uncertain-identity refusal checks, dead-thread-in-live-host refusal, reader-admission/compaction races, strict-reader/writer admission interleavings, full-UUID collision retry without overwriting existing evaluation records, immutable `gen_<N>` after `record_evaluation()`, and crash cleanup before/after `gen_<N>` promotion.
3. **IMI-3 (`ModelInstance`, `InstanceScope`, Transactional Refresh & `ModelInstanceFactory`):** Implement lifecycle state machine (`_WriterLease` continuous from `create()`/`resume()` until `close()`, internal lease reuse in `checkpoint()`/`evaluate(save_record=True)`, `FAILED`/`CLOSED` rejection), standardized `instance_scope=` ownership engine (raw `_parameters`/`_buffers`/`_modules`, 5-point optimizer checks, fast `_OptimizerOwnershipFingerprint` avoiding unnecessary per-step refreshes while catching lazy `Adam`/`AdamW` materialization & storage replacement, transactional `refresh_lease()` preserving `old_lease` on failure or marking `FAILED`), verified `UVMParameter`/`Optimizer.param_groups`/buffer/state transfer & rollback verification, class-independent forward-inspection vs. task-required `evaluate()`/`record_evaluation()` enforcement, `bind_rng_context` task integration, 3-model coexistence suite, and documentation.
   - *Acceptance Criteria:* Deterministic tests pass for lazy `Adam`/`AdamW` state registration, zero unnecessary refreshes on steady-state steps $2..N$, optimizer-state aliasing, `UVMParameter` / `Optimizer.param_groups` identity preservation + buffer/state storage replacement across `to(device)`, partial-OOM rollback lease restoration, failed refresh preserving old lease or marking `FAILED`, all session writer-lock & cross-process `resume()` tests, resumed RNG continuity, class-independent `load_for_evaluation(task=None)` vs. `evaluate()`/`record_evaluation()` rejection, and 3-model isolation (`PPE`, `Seatbelt`, `Pipe`, regressor) with `@pytest.mark.cuda` parity where available.

### 13.3 Remaining Technical Limitations & Unresolved Operational Risks
- **Verification Status:** Design properties and interleaving proofs remain **unverified at runtime until IMI-1 through IMI-3 are implemented and pass the deterministic multi-process integration suite** in Section 12.
- **Process-Global PyTorch State & External Augmentations:** `set_seed`, `DataLoader` workers outside deterministic per-worker seeding, third-party transforms/layers ignoring `torch.Generator`, and global `cudnn` flags are not thread-isolated; concurrent multi-model GPU runs requiring determinism still require separate OS processes.
- **Unverified / Partial Transfer Internals on Current `main`:** Verified source shows `UVMModule.to()` (`uvm/core/module.py:249-273`) and `Optimizer.to()` (`uvm/training/optimizers.py:209-222`) perform **no internal rollback** on mid-transfer CUDA OOM; safe rollback relies on `ModelInstance.to()` orchestration and disk checkpoint recovery if rollback itself OOMs.
- **Conservative Stale-Lock Behavior Under Uncertain Identity:** Where OS `process_start_id` is unavailable/unreadable or a reader thread crashed inside a live host process, lock ownership is treated conservatively as uncertain and recovery refuses loudly rather than risking data corruption.
- **Scope, Opaque Custom Objects & Cross-Device RNG:** Separate `ModelInstanceFactory()` instances do not detect cross-factory aliasing without shared `instance_scope`; opaque C-extension/private fields in third-party tasks cannot be inspected; CPU vs. CUDA PRNG streams are inherently non-equivalent across hardware devices.
- **Local Filesystem Atomicity & Power-Loss Durability:** Requires local NTFS (Windows) or local POSIX (Linux) semantics (legacy NFS/SMB mounts unsupported); `fsync` before `os.replace` guarantees atomic metadata visibility while host power-loss directory durability depends on OS storage ordering.

### 13.4 Decisions Requiring Project-Owner Approval (Pending Review)
1. **Milestone Governance & Package Boundary:** Approve executing **UVM Independent Model Instances v0.1** ahead of **UVM Vision v0.1**, adding `uvm/instances/` and extracting `LegacyClassificationTask` into `uvm/evaluation/tasks.py`.
2. **Checkpoint Schema, Non-Self-Referential Hashing & RNG Continuation:** Approve derived non-injectable `OutputSchema.schema_hash`, embedding `"instance_binding"`, `"scoped_rng_state"`, and `"sampler_state"` inside `CHECKPOINT_FORMAT_VERSION = 3`, and explicit `require_exact_device_rng` / `restore_global_rng` / `allow_partial_cuda_rng_restore` semantics.
3. **Class-Independent Evaluation & Complete Schema Compatibility Contract:** Approve allowing `load_for_evaluation(task=None)` read-only forward inspection while requiring compatible `TrainableTaskProtocol` for both `evaluate()` and `record_evaluation()` on non-classification/class-independent models.
4. **Unified Level 0–3 Lock, Process-Start Identity, Full-UUID Evaluations & Fast Ownership Fingerprint:** Approve continuous session `_WriterLease`, takeover gate rules, OS `process_start_id` conservative recovery, non-overwriting full-UUID evaluation persistence, and `_OptimizerOwnershipFingerprint`-gated `InstanceScope.refresh_lease()`.
5. **Owner Review Gate:** Explicit project-owner approval of this architecture proposal is required before **IMI-1** implementation begins.
