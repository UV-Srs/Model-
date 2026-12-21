# UVM Vision v0.3-A — Architecture & Technical Specification (Hardened)

**Status:** Architecture & Technical Specification (Design Only — Implementation Not Started)  
**Target Subsystems:** `uvm.ops`, `uvm.layers`, `uvm.architectures`, `uvm.vision`, `uvm.data.vision`, `uvm.tasks`, `uvm.evaluation`, `uvm.instances`, `uvm.export`, `uvm.inference`, `uvm.api`  
**Capabilities Covered:**
1. **Semantic Segmentation** (`semantic_segmentation`)
2. **Standalone Regression** (`regression`)
3. **Object Counting** (`counting`)

> **Governance Note:** This document specifies the architecture and contracts for **UVM Vision v0.3-A**. No production Python code is modified or implemented at this stage. All designs strictly preserve UVM's zero-pretrained-weights policy, no-`torch.nn.*`-shortcut rule (except the isolated ONNX export shim in `uvm/export/onnx.py`), and existing DAG package boundaries.

---

## 1. Existing Architecture Audit (Code-Verified)

### 1.1 Repository & Branch Baseline
- Audited on branch `qa` (`4864aa322e3d6cdd1f86447d2d09e8f144768f3d`, synchronized with `origin/main` after PR #15 `Deploy v0.1` and PR #16 documentation consolidation).
- **119** Python source files across `14` `uvm/` packages; **84** Python test files across `tests/`.

### 1.2 Verified Reusable Components & Actual Gaps
| Subsystem | Verified Existing Implementation | Compatibility & Required Extensions for Vision v0.3-A |
| :--- | :--- | :--- |
| `uvm.core.contracts` | `TrainableTaskProtocol`, `SchemaAwareTaskProtocol`, `ModelSpecAwareTaskProtocol`, `RNGScopedTaskProtocol`, `PredictableTaskProtocol`, `TaskStepResult`, `TaskEvalResult` | All 3 new tasks can implement all 5 structural protocols directly without altering `uvm.core.contracts`. |
| `uvm.core.schema` | `OutputSchema(task_type, output_kind, fields, vocabulary=None, units={}, schema_version=1, metadata={})` | Already supports `vocabulary=None`, `units`, and `metadata` (JSON-safe, hashed into `schema_hash`). |
| `uvm.ops` & `uvm.layers` | `Conv2d`, `Linear`, `BatchNorm2d`, `LayerNorm`, `ResidualBlock`, `ConvBNAct`, `SPPContext`, `UpsampleNearest2d`, `AdaptiveAvgPool2d`, `Flatten`, activations, `log_softmax`, `cross_entropy_loss` | Missing `pixel_cross_entropy_loss`, `dice_loss`, `mse_loss`, `l1_loss`, `huber_loss`, and optional `upsample_bilinear2d`. |
| `uvm.architectures` | `UVMBackbone` (`C2` stride 4, `C3` stride 8, `C4` stride 16, `C5` stride 32 via `out_indices`), `UVMPANNeck` (`P3`–`P5` at strides `8, 16, 32`), `UVMFCOSDetector` | `UVMBackbone` + `UVMPANNeck` reuse cleanly for `UVMSegmenter`, `UVMRegressor`, and `UVMCounter`. |
| `uvm.data.vision` | `VisionTaskKind = Literal["classification", "detection"]`, `UVMNativeDatasetConfig` (`task_type in {"classification", "detection"}`), `resolve_safe_path`, `sha256_file`, `load_json_mapping`, `load_jsonl_records`, `collate.py` (`valid_regions`, `valid_mask`) | Must expand `VisionTaskKind` and add native dataset loaders/collators/augmentations for segmentation, regression, and counting. |
| `uvm.evaluation` | `EvaluationSnapshot`, `MetricSpec`, `KNOWN_METRIC_SPECS` (currently includes `"mean_iou"` for detection box TP Mean IoU) | Must use `seg_mean_iou` (not `"mean_iou"`) for semantic segmentation and add regression/counting `MetricSpec` entries. |
| `uvm.instances` | `ModelBuilderRegistry` (`uvm_mnist_cnn`, `uvm_backbone`, `uvm_classifier`, `uvm_fcos_detector`), `ModelInstanceFactory` | Register `uvm_segmenter`, `uvm_regressor`, `uvm_counter`. |
| `uvm.export` & `uvm.inference` | `export_deployment_bundle`, `export_onnx_model`, `verify_onnx_parity`, `DeployedPredictor` (currently handles **only** `"classification"` and `"detection"`) | **Target denormalization does NOT exist yet in `DeployedPredictor`.** Must add `postprocess_segmentation`, `postprocess_regression` (with denormalization), and `postprocess_counting` in Stage V3-A4. |
| `uvm.api` | `DatasetPreparationConfig`, `_build_vision_task(vocabulary: ClassVocabulary, ...)`, `_build_eval_task`, `export_for_deployment` | `_build_vision_task` and `PreparedDatasetBundle.vocabulary` currently assume non-`None` `ClassVocabulary`; must allow `vocabulary: ClassVocabulary | None` for regression/counting. |

---

## 2. Semantic Segmentation Architecture

### 2.1 Contracts, Target Representation & Schemas
- **Task Type:** `VISION_SEGMENTATION_TASK_TYPE = "semantic_segmentation"`
- **OutputSchema:**
  - `task_type="semantic_segmentation"`, `output_kind="dense_class_logits"`, `fields=("seg_logits",)`
  - `vocabulary=ClassVocabulary(...)` (`num_classes >= 2`, e.g., `("background", "pipe")` for binary)
  - `metadata={"ignore_index": 255}` (default `255`; must be an `int` outside `[0, num_classes)`).
- **Pixel-Level Target Contract (`SegmentationMask` / `SegmentationBatch`):**
  - Unbatched `(H, W)` or batched `(N, H, W)`, `dtype=torch.int64`.
  - Valid entries: `0 <= y < num_classes` or `y == ignore_index`. Any other value raises `UVMDataValidationError`.
- **Input Padding, Valid Regions & Original-Image Restoration:**
  - Collation (`make_segmentation_collate_fn`) pads images with `0.0` and pads masks with `ignore_index` outside each sample's `valid_region = (0, 0, w_cur, h_cur)`, matching `valid_mask`.
  - During `predict()` / `DeployedPredictor.predict()`, raw logits `(N, K, H_pad, W_pad)` are cropped to `valid_region` `(vx0, vy0, vx1, vy1)` and, if `target_size_hw` resized the input, restored to `(orig_h, orig_w)` using nearest-neighbor resizing on argmax class IDs (or bilinear on probabilities followed by argmax).

### 2.2 Feature Extraction & Decoder (`UVMSegmenter`)
- Reuses `UVMBackbone(out_indices=(2, 3, 4, 5))` + `UVMPANNeck` (`P3, P4, P5`) without modifying either module.
- `UVMFPNSegDecoder` projects `C2` (`1x1` `ConvBNAct` to width `F`), fuses `P5 -> P4 -> P3 -> C2` via `UpsampleNearest2d(2)` + `ConvBNAct`, applies `1x1` `Conv2d(F, num_classes)`, and upsamples to input canvas `(N, K, H, W)`.

```mermaid
flowchart LR
    IMG["Input (N, C, H, W)"] --> BB["UVMBackbone (C2..C5)"]
    BB -->|C3,C4,C5| NECK["UVMPANNeck (P3,P4,P5)"]
    BB -->|C2| DEC["UVMFPNSegDecoder (Top-Down Fuse + ConvBNAct)"]
    NECK -->|P3,P4,P5| DEC
    DEC --> HEAD["1x1 Conv2d -> Upsample to (N, K, H, W)"]
```

### 2.3 Loss Functions & Edge-Case Policies
1. **Pixel Cross-Entropy Loss (`pixel_cross_entropy_loss` in `uvm.ops.losses`):**
   - Computed in `float32` over valid pixels $\Omega = \{(n, h, w) : y_{n,h,w} \neq \text{ignore\_index}\}$ via `log_softmax`.
   - **All-Ignored Batch Behavior:** When $|\Omega| == 0$, return differentiable zero `(logits.sum() * 0.0).to(torch.float32)` (never `0/0` NaN), and report `valid_pixels=0.0` in `TaskStepResult.metrics`.
2. **Multi-Class Soft Dice Loss (`dice_loss` in `uvm.ops.losses`):**
   - **Class Inclusion Policy (`include_absent_classes: bool = False` default):**
     - By default (`False`), only classes with **non-empty ground-truth support** in the valid pixels of the current batch ($|\{y == c\} \cap \Omega| > 0$) are averaged into $\mathcal{L}_{\text{Dice}}$.
     - *Why:* If a class is absent from ground truth ($G_c = 0$), its numerator $2\sum p_c g_c + \epsilon = \epsilon$ while its denominator $\sum p_c + \epsilon$ can still be large, penalizing small false-positive probabilities disproportionately and destabilizing early training. If `include_absent_classes=True` is explicitly selected, absent classes with non-zero predicted probability are included with smooth $\epsilon = 10^{-6}$.
   - **All-Ignored Batch Behavior:** When $|\Omega| == 0$, return differentiable zero `(logits.sum() * 0.0).to(torch.float32)`.
3. **Composite Loss:** $\mathcal{L} = \lambda_{\text{CE}} \mathcal{L}_{\text{CE}} + \lambda_{\text{Dice}} \mathcal{L}_{\text{Dice}}$ (default $\lambda_{\text{CE}} = 1.0, \lambda_{\text{Dice}} = 0.5$).

### 2.4 Confusion Matrix, Numerical Overflow & Absent-Class Metrics
- **Confusion Matrix Accumulation:**
  - Computed in `torch.int64` on CPU/device via `torch.bincount(targets_valid * num_classes + preds_valid, minlength=num_classes * num_classes).reshape(K, K)`.
  - **Overflow Safety:** `int64` supports up to $9.22 \times 10^{18}$ pixels (even $10^6$ 4K images is $< 10^{13}$ pixels, 6 orders of magnitude below `int64` max). Never accumulate in `int32` or `float32`.
- **Absent-Class IoU & Dice Policy (`compute_segmentation_metrics`):**
  - For class $c$: $\text{TP}_c = M_{cc}$, $\text{FP}_c = \sum_{i \neq c} M_{ic}$, $\text{FN}_c = \sum_{j \neq c} M_{cj}$, $\text{Union}_c = \text{TP}_c + \text{FP}_c + \text{FN}_c$.
  - **Class absent from GT *and* never predicted ($\text{Union}_c == 0$):** Excluded from `seg_mean_iou` and `mean_dice` denominator (`per_class_iou[c]` omitted or `None` in detail dict) so absent classes do not artificially inflate or deflate mean scores.
  - **Class absent from GT ($\text{TP}_c + \text{FN}_c == 0$) *but predicted* ($\text{FP}_c > 0$):** $\text{Union}_c = \text{FP}_c > 0$, so `per_class_iou[c] = 0.0` and `per_class_dice[c] = 0.0`, and class $c$ **is included** in `seg_mean_iou` and `mean_dice` (penalizing false-positive hallucinations).
  - **All-Ignored Evaluation:** If total valid pixels across the dataset $= 0$, raise `UVMDataValidationError` (fail-loud; cannot evaluate empty ground truth).

---

## 3. Standalone Regression Architecture

### 3.1 Contracts, Output Schema & Denormalization
- **Task Type:** `VISION_REGRESSION_TASK_TYPE = "regression"`
- **OutputSchema:**
  - `task_type="regression"`, `output_kind="continuous_vector"`, `fields=tuple(target_names)` (length $D \ge 1$)
  - `vocabulary=None` (no `ClassVocabulary` dependency)
  - `units=Mapping[str, str]` (e.g., `{"diameter_mm": "mm"}`)
  - `metadata={"target_dim": D, "target_normalization": {"mean": [...], "std": [...]}}` (when normalization is configured).
- **Important Code-Verified Finding on `DeployedPredictor`:**
  - Inspection of [uvm/inference/predictor.py](file:///C:/UVM/uvm/inference/predictor.py#L144-L216) confirms that **`DeployedPredictor` currently supports only `"classification"` and `"detection"` and has NO target denormalization logic.**
  - **Required V3-A4 Implementation:**
    1. Add `TargetNormalization` (`mean: tuple[float, ...]`, `std: tuple[float, ...]`, `std > 0`, finite, length $D$) parsing & validation in `uvm/inference/contracts.py` (or `uvm/core/schema.py` / `uvm/vision/`).
    2. Add `postprocess_regression(raw_preds, *, output_schema: OutputSchema) -> RegressionInferenceOutput` in `uvm/inference/postprocessing.py` that checks `assert_finite(raw_preds)`, extracts `target_normalization` from `output_schema.metadata` (validating length $D == \text{len(fields)}$ and `std > 0`), and returns both `values` (denormalized physical/target units: $\hat{y} = \hat{y}_{\text{norm}} \cdot \sigma + \mu$) and `raw_values` (if normalized).
    3. Route `self.task_type == "regression"` in `DeployedPredictor.predict()` (both `.pt`/`.safetensors` and `.onnx` backends).
  - **Checkpoint & Compatibility:** Because `TargetNormalization` lives inside `OutputSchema.metadata`, it is hashed into `output_schema_hash`, checked on every `ModelInstance` load, `load_portable_weights_pt`, and `load_and_validate_bundle` (preventing silent scale/unit mismatches across checkpoints).

### 3.2 Missing Target Masking, Losses & Metrics
- **Target Contract:** `targets: (N, D) float32`, optional `valid_target_mask: (N, D) bool`. If `valid_target_mask` is `None`, any `NaN`/`Inf` in `targets` raises `UVMDataValidationError`. If `valid_target_mask` is provided, masked-out entries (`False`) may be `NaN` in raw storage (replaced with `0.0` *after* masking) and are excluded from loss and metrics; all unmasked entries (`True`) must be finite.
- **Losses (`mse_loss`, `l1_loss`, `huber_loss` in `uvm.ops.losses`):**
  - Support `mask: torch.Tensor | None` and `reduction in ("mean", "sum", "none")`. With `mask`, `"mean"` divides by $\max(|M|, 1)$ and returns differentiable zero if $|M| == 0$.
- **Per-Target & Aggregate Metrics (`compute_regression_metrics`):**
  - Computed in **denormalized original units** over valid masked entries per dimension $d \in [0, D)$: `per_target_mae`, `per_target_mse`, `per_target_rmse`, `per_target_r2`, plus aggregate macro-averages `mae`, `mse`, `rmse`, `r2`.
  - **$R^2$ Edge Cases:**
    - If valid sample count for target $d$ is $< 2$ or $\text{SS}_{\text{tot}, d} = \sum (y_{i,d} - \bar{y}_d)^2 \le 10^{-12}$ (constant targets): `per_target_r2[d]` is undefined and reported as `None` in detailed diagnostics (never `NaN`/`Inf` or `0.0` masquerading as a valid $R^2$); `TaskEvalResult.metrics["r2"]` averages only defined targets (or `0.0` with `r2_defined=0.0` auxiliary flag if all targets are constant/single-sample).

---

## 4. Object Counting Architecture

### 4.1 Scope Separation & Approach Comparison
| Approach | Status in Vision v0.3-A | Annotation Requirement | Output & Notes |
| :--- | :--- | :--- | :--- |
| **1. Trainable `UVMCounter` (Direct Count Regression)** | **Primary In-Scope Implementation** | Scalar non-negative count per image (`count >= 0`) | Single tensor `(N, 1)` via `Softplus` over `UVMBackbone` + global pool + MLP. |
| **2. Detection-Assisted Counting** | **Separate Inference Utility (No New Training)** | Bounding boxes (already trained `UVMFCOSDetector`) | `count_from_detections(det_pred)` helper on `DetectionPrediction` / `DetectionInferenceOutput`; kept strictly separate from trainable `UVMCounter`. |
| **3. Density-Map Counting** | **Explicitly Deferred to Vision v0.3-B** | Point-coordinate annotations + Gaussian kernel generator | Deferred because point-annotation dataset contracts, EXIF point transforms, and Gaussian density-map targets do not exist in UVM yet. |

- **Multi-Class Counting:** **Deferred** to keep v0.3-A focused on single-target total object count (`D = 1`). Multi-class counting can reuse `UVMRegressor` with `D = num_classes` and non-negative `Softplus` activation in a later stage.

### 4.2 Prediction Semantics, Zero-Scene & MAPE Handling
- **Raw vs. Rounded Predictions:** `UVMCounter` and `CountingPrediction` / `CountingInferenceOutput` expose `raw_counts: torch.Tensor` (`(N,) float32 >= 0` from `Softplus`) as the primary continuous output for loss/gradient/MAE/RMSE evaluation, plus an explicit `rounded_counts: torch.Tensor` (`torch.round(raw_counts).to(torch.int64)`) convenience property for discrete reporting.
- **Zero-Scene Behavior (`count == 0`):** Valid first-class sample. `Softplus` allows arbitrarily close-to-zero predictions ($\ge 0$).
- **MAPE on Zero Targets:** Standard $\text{MAPE} = \frac{|c - \hat{c}|}{c}$ divides by zero when $c = 0$. Therefore:
  - Primary metrics are `count_mae`, `count_rmse`, and `mean_count_error` (signed bias $\frac{1}{N}\sum(\hat{c}_i - c_i)$), which are always finite for `count == 0`.
  - `zero_scene_mae` is reported separately over `{i : c_i == 0}` when zero-count samples exist.
  - `non_zero_mape` is computed **only** over `{i : c_i > 0}` (omitted if no positive-count samples exist), never dividing by zero.

---

## 5. Native Dataset Contracts (`uvm_native` v1 Extensions)

All three formats reuse `uvm/data/vision/io.py` (`resolve_safe_path`, `sha256_file`, `load_json_mapping`, `load_jsonl_records`) — rejecting `..`, backslashes, absolute paths, and symlinks escaping `dataset_root` with `UVMDataValidationError`.

### 5.1 Semantic Segmentation (`task_type="semantic_segmentation"`)
- **`dataset.json`:**
```json
{
  "format": "uvm_native",
  "format_version": 1,
  "task_type": "semantic_segmentation",
  "ignore_index": 255,
  "vocabulary": {"num_classes": 2, "classes": ["background", "pipe"], "vocabulary_version": 1, "vocabulary_hash": "..."},
  "splits": {"train": {"manifest": "splits/train.jsonl", "num_samples": 100, "sha256": "..."}}
}
```
- **`splits/train.jsonl`:** `{"image": "images/0.png", "mask": "masks/0.png", "image_id": "s_0", "height": 128, "width": 128}`
- **Validation:** `mask` must be a lossless single-channel (`L` or `P`) PNG matching image `(H, W)` exactly; all pixel values must be in `[0, num_classes)` or equal `ignore_index`.

### 5.2 Regression (`task_type="regression"`)
- **`dataset.json`:**
```json
{
  "format": "uvm_native",
  "format_version": 1,
  "task_type": "regression",
  "target_names": ["inner_diameter_mm", "wall_thickness_mm"],
  "units": {"inner_diameter_mm": "mm", "wall_thickness_mm": "mm"},
  "splits": {"train": {"manifest": "splits/train.jsonl", "num_samples": 100, "sha256": "..."}}
}
```
- **`splits/train.jsonl`:** `{"image": "images/0.png", "targets": [42.5, 3.1], "valid_mask": [true, true], "image_id": "r_0"}`
- **Validation:** `len(targets) == len(target_names) >= 1`; if `valid_mask` is omitted, all `targets` must be finite floats/ints (non-booleans); if `valid_mask` is provided, `len(valid_mask) == len(targets)` of strict `bool`, and unmasked entries (`True`) must be finite.

### 5.3 Counting (`task_type="counting"`)
- **`dataset.json`:**
```json
{
  "format": "uvm_native",
  "format_version": 1,
  "task_type": "counting",
  "unit": "objects",
  "splits": {"train": {"manifest": "splits/train.jsonl", "num_samples": 100, "sha256": "..."}}
}
```
- **`splits/train.jsonl`:** `{"image": "images/0.png", "count": 0, "image_id": "c_0"}`
- **Validation:** `count` must be a finite non-boolean numeric value `>= 0` (typically `int`); negative, `NaN`, `Inf`, or boolean values raise `UVMDataValidationError`.

---

## 6. Compatibility Verification Against Existing Interfaces

| Existing Symbol | Verified Signature / Behavior | Required Extension |
| :--- | :--- | :--- |
| `TrainableTaskProtocol` | `move_batch_to_device`, `train_step -> TaskStepResult`, `evaluate -> TaskEvalResult` | Implemented directly by all 3 tasks; no protocol changes needed. |
| `ModelSpecAwareTaskProtocol` | `validate_model_spec(model_spec: ModelSpec) -> None` | Implemented directly by all 3 tasks. |
| `OutputSchema` | `task_type`, `output_kind`, `fields`, `vocabulary: ClassVocabulary | None`, `units: Mapping[str, str]`, `metadata` | Supports all 3 schemas natively without modifying `uvm/core/schema.py`. |
| `ModelBuilderRegistry` | `register(architecture_name, builder(spec, device) -> UVMModule)` | Register `"uvm_segmenter"`, `"uvm_regressor"`, `"uvm_counter"` in `uvm/instances/factory.py`. |
| `uvm.api.training._build_vision_task` | Currently requires `vocabulary: ClassVocabulary` (non-optional) | Update signature to `vocabulary: ClassVocabulary | None` and pass `output_schema` / target metadata from `PreparedDatasetBundle`. |
| `uvm.api.evaluation._build_eval_task` | Currently handles only `"classification"` and `"detection"` | Add `"semantic_segmentation"`, `"regression"`, and `"counting"` branches. |
| `DeployedPredictor` | Currently handles only `"classification"` and `"detection"` (no denormalization) | Add `"semantic_segmentation"`, `"regression"` (with `TargetNormalization` denormalization), and `"counting"` in `uvm/inference/postprocessing.py`, `loader.py`, `predictor.py`. |

---

## 7. Implementation Stages, Acceptance Criteria & Dependencies

1. **Stage V3-A1 — Ops, Losses, Metrics & Architectures:** *(Depends on: merged `main`)*
   - **Deliverables:** `pixel_cross_entropy_loss`, `dice_loss`, `mse_loss`, `l1_loss`, `huber_loss` (`uvm/ops/losses.py`); `compute_segmentation_metrics`, `compute_regression_metrics`, `compute_counting_metrics` (`uvm/vision/metrics.py`); `UVMSegmenter`, `UVMRegressor`, `UVMCounter` (`uvm/architectures/`).
   - **Completion Criteria:** All unit, shape, `float64` `gradcheck`, all-ignored/constant-$R^2$/zero-scene edge-case tests pass; Ruff & strict Mypy clean.
2. **Stage V3-A2 — Vision Contracts, Dataset Adapters & Augmentations:** *(Depends on: V3-A1)*
   - **Deliverables:** `SegmentationMask`/`SegmentationBatch`, `RegressionBatch`, `CountingBatch`; `uvm_native` v1 loaders & validators; mask-aware EXIF alignment, collation (`ignore_index` padding), and deterministic augmentations.
   - **Completion Criteria:** Path-traversal/symlink/invalid-mask/non-finite-target rejection tests and spawn DataLoader determinism tests pass.
3. **Stage V3-A3 — Task Runtimes, Instance Integration, Evaluation & APIs:** *(Depends on: V3-A1, V3-A2)*
   - **Deliverables:** `VisionSemanticSegmentationTask`, `VisionRegressionTask`, `VisionCountingTask`; `ModelBuilderRegistry` built-ins; `KNOWN_METRIC_SPECS` updates; `uvm.api` (`prepare_dataset`, `train_model`, `evaluate_model`, `compare_models`) support.
   - **Completion Criteria:** Synthetic training convergence, checkpoint/resume parity, and `ModelInstance` lifecycle tests pass with zero regressions to classification/detection.
4. **Stage V3-A4 — Export, Standalone Inference & End-to-End Tests:** *(Depends on: V3-A3)*
   - **Deliverables:** `uvm.export` / `uvm.inference` support (`postprocess_segmentation`, `postprocess_regression` with `TargetNormalization` denormalization, `postprocess_counting`, `count_from_detections`), ONNX parity tests, and full E2E integration tests + AST import-boundary checks.
   - **Completion Criteria:** `.pt` and `.onnx` (`onnxruntime` CPU) parity passes for all 3 architectures; `uvm.inference` remains isolated from `uvm.training`, `uvm.data`, `uvm.instances`, and `uvm.api`; full repo suite, Ruff, and strict Mypy pass.
