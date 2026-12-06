# UVM — Project Structure Specification

**Document Status:** Updated for `UVM Core v0.2` (`uvm/core2` — CPU Validated, CUDA Pending)

---

## 1. Official Repository Layout

```text
UVM/
├── AGENTS.md                       # Canonical entry point & rules for AI coding agents
├── CLAUDE.md                       # Claude agent entrypoint pointing to AGENTS.md
├── pyproject.toml                  # Package metadata, pinned deps, pytest/ruff/mypy config
├── README.md                       # Project overview, milestone roadmap & quickstart
├── CHANGELOG.md                    # Semantic-versioned release history
├── CONTRIBUTING.md                 # GitHub milestone, branching, PR & release conventions
├── .gitignore                      # Excludes datasets/, experiments/, trained_models/, *.pt/*.onnx/*.safetensors, .venv/, caches
│
├── uvm/                            # Primary Python package
│   ├── __init__.py
│   ├── core/                       # Module, Parameter, Device, Reproducibility, Exceptions, Identity
│   ├── ops/                        # Stateless ops: linear, conv, pooling, shape, activations, normalization, losses
│   ├── layers/                     # Stateful NN layers (init, Linear, Conv2d, activations, normalization, ResidualBlock)
│   ├── architectures/              # Custom UVM architectures (UVMMnistCNN, UVMBackbone, future modalities)
│   ├── geometry/                   # Box math, keypoints, camera/scale calibration, measurement engine
│   ├── tasks/                      # Task heads, losses, postprocessors, task contracts (CV & future modalities)
│   ├── data/                       # Dataset validation, explicit format converters, splits, transforms, loaders
│   ├── training/                   # Optimizers, schedulers, clipping, history, callbacks, Trainer, checkpoints
│   ├── evaluation/                 # Held-out evaluation runner, task metrics, scientific comparison reports
│   ├── inference/                  # Standalone prediction runtime using independent model bundles
│   ├── export/                     # Independent model bundler, native & ONNX export + parity verifier
│   └── api/                        # Unified high-level SDK & validated task config schemas
│
├── configs/                        # Versioned YAML/JSON task & experiment configuration templates
├── datasets/                       # Local dataset storage (gitignored except schemas/README)
├── experiments/                    # Experiment tracking runs & comparison logs (gitignored)
├── trained_models/                 # Independent saved model bundles by <model_id> (gitignored)
├── notebooks/                      # Exploratory analysis & visualization notebooks
├── tests/                          # Automated unit, gradient, numerical, integration, convergence, device tests
│   ├── unit/
│   ├── gradients/
│   ├── integration/
│   ├── convergence/
│   └── device/
├── examples/                       # End-to-end runnable milestone scripts (train_mnist_cnn.py, train_gpu_foundation.py, train_core_v0_2.py)
└── docs/                           # Architecture, roadmap, standards, testing, agent maps, ADRs
    ├── ARCHITECTURE_MAP.md
    ├── CORE_V0_1_VALIDATION_PLAN.md
    ├── CORE_V0_2_GUIDE.md
    ├── DATA_FLOW.md
    ├── DECISION_LOG.md
    ├── DEPENDENCY_GRAPH.md
    ├── DEPENDENCY_PLAN.md
    ├── DEVELOPMENT_GUIDE.md
    ├── DEVELOPMENT_ROADMAP.md
    ├── ENGINE_EVOLUTION_ROADMAP.md
    ├── ENGINEERING_STANDARDS.md
    ├── MODULE_REFERENCE.md
    ├── PROJECT_STRUCTURE.md
    ├── TESTING_STRATEGY.md
    ├── UVM_ARCHITECTURE.md
    ├── UVM_GPU_FOUNDATION.md
    ├── UVM_GPU_TRAINING_GUIDE.md
    └── UVM_GPU_VALIDATION.md
```

---

## 2. Milestone-to-Structure Traceability

Every official milestone maps cleanly into this structure without needing disruptive rewrites:

| Milestone | Target Directories & Modules |
| :--- | :--- |
| **1. UVM Foundation** | `docs/`, `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, directory skeleton |
| **2. UVM Core v0.1** | `pyproject.toml`, `.gitignore`, `uvm/core/`, `uvm/ops/`, `uvm/layers/`, `uvm/architectures/`, `uvm/training/`, `uvm/evaluation/`, `examples/`, `tests/` |
| **3. UVM Core v0.2** | `uvm/layers/` (`BatchNorm2d`, `LayerNorm`, `ResidualBlock`), `uvm/training/` (schedulers, clipping, callbacks, history), `uvm/core/` (determinism) |
| **4. UVM Backbone v0.1** | `uvm/architectures/` (`UVMBackbone`, multi-scale fusion, shape & complexity reporter), `configs/` |
| **5. UVM Vision v0.1** | `uvm/tasks/` subpackages (`classification`, `detection`, `semantic_segmentation`, `instance_segmentation`, `counting`, `anomaly_detection`, `keypoint_detection`, `tracking`) |
| **6. UVM Geometry v0.1** | `uvm/geometry/` (box/keypoint math, homography, scale calibration, measurement engine), `uvm/tasks/measurement/` |
| **7. UVM Trainer v0.1** | `uvm/data/` (validators, format converters, splits, transforms, loaders), `uvm/evaluation/`, `uvm/api/` (training/data/eval config & API) |
| **8. UVM Deploy v0.1** | `uvm/inference/`, `uvm/export/` (independent bundles, ONNX + parity verification), `uvm/api/` (predict/save/load/export), `trained_models/` |
| **9. UVM Studio v0.1** | `uvm/platform/` (added in this milestone: FastAPI backend, job queue, web UI consuming `uvm.api`) |
| **10. UVM Multimodal v0.1** | `uvm/data/{text,audio}/`, `uvm/layers/{sequence,spectral}/`, `uvm/architectures/{vision,nlp,audio}/`, `uvm/tasks/{vision,nlp,audio}/` |
| **Future Custom Autograd** | `uvm/autograd/` (plugs cleanly behind `uvm/ops/` and `uvm/core/UVMParameter`) |

---

## 3. Structural Refinements & Justification

1. **Dedicated `tests/` Sub-Suites (`unit/`, `gradients/`, `integration/`, `convergence/`, `device/`):**
   - Enables fast unit-level feedback (`pytest tests/unit`) while isolating slower convergence benchmarks and `float64` finite-difference gradient checks via pytest markers.
2. **Task-Modular Subpackages under `uvm/tasks/` (`UVM Vision v0.1` & `UVM Geometry v0.1`):**
   - Each vision task lives in its own subpackage (`head.py`, `loss.py`, `metrics.py`, `postprocess.py`, `schema.py`) so tasks remain cleanly decoupled and independently testable.
3. **No Generic `uvm/utils/` Dumping Ground:**
   - Foundation utilities reside explicitly in `uvm/core/` (devices, seeds, exceptions, atomic I/O, unique IDs) or inside the domain package they serve (`uvm/geometry/`, `uvm/ops/`).
4. **Deferred Creation of `uvm/platform/` and `uvm/autograd/`:**
   - Reserved in the architecture for **UVM Studio v0.1** and the future custom autograd engine so the active package tree remains free of empty/unused code modules during early milestones.
