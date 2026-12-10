"""Tests for minimum vision task interfaces, IMI lifecycle compatibility, and DAG purity."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest
import torch

from uvm.core.contracts import (
    RNGScopedTaskProtocol,
    SchemaAwareTaskProtocol,
    TaskEvalResult,
    TaskStepResult,
    TrainableTaskProtocol,
)
from uvm.core.device import is_cuda_available
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.module import UVMModule
from uvm.core.reproducibility import ScopedRNGContext
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import ModelSpec, TrainingSpec
from uvm.evaluation import LegacyClassificationTask
from uvm.instances import ModelBuilderRegistry, ModelInstanceFactory
from uvm.layers import Conv2d, CrossEntropyLoss, Flatten, Linear
from uvm.tasks import (
    VISION_CLASSIFICATION_TASK_TYPE,
    VISION_DETECTION_FIELDS,
    VISION_DETECTION_TASK_TYPE,
    VisionClassificationBatch,
    VisionClassificationTaskProtocol,
    VisionDetectionBatch,
    VisionDetectionTaskProtocol,
    VisionTaskProtocol,
    build_vision_classification_schema,
    build_vision_detection_schema,
    canonicalize_detection_boxes,
    extract_vision_input_spec,
    format_detection_boxes,
    parse_detection_schema_box_contract,
    validate_classification_logits,
    validate_detection_outputs,
    validate_vision_classification_schema,
    validate_vision_detection_schema,
    validate_vision_model_spec,
    validate_vision_task_model_spec,
)
from uvm.vision import (
    AdaptedClassificationSample,
    AdaptedDetectionSample,
    BoundingBoxes,
    BoxFormat,
    ChannelSemantics,
    ClassificationDatasetAdapterProtocol,
    CoordinateSystem,
    DetectionAnnotation,
    DetectionBatch,
    DetectionDatasetAdapterProtocol,
    ImageNormalization,
    PixelRangePolicy,
    VisionImage,
    VisionImageBatch,
    VisionInputSpec,
    validate_classification_adapter_sample,
    validate_detection_adapter_sample,
)


class _TinyDummyDetector(UVMModule):
    """Minimal UVMModule stub verifying IMI-3 lifecycle integration without building a detector."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.stem = Conv2d(3, 4, kernel_size=3, padding=1)
        self.head = Linear(4 * 16 * 16, num_classes * 5)
        self.flat = Flatten()
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.flat(self.stem(x)))


class _StubVisionDetectionTask:
    """Minimal concrete test double satisfying VisionDetectionTaskProtocol."""

    task_name: str = VISION_DETECTION_TASK_TYPE

    def __init__(
        self,
        *,
        vocabulary: ClassVocabulary,
        input_spec: VisionInputSpec | None,
        requires_input_spec: bool = True,
        box_format: BoxFormat = BoxFormat.XYXY,
        coordinate_system: CoordinateSystem = CoordinateSystem.ABSOLUTE,
        output_schema: OutputSchema | None = None,
        corrupt_predictions: str = "none",
    ) -> None:
        self._vocab = vocabulary
        self._input_spec = input_spec
        self._requires_input_spec = requires_input_spec
        self._box_format = box_format
        self._coordinate_system = coordinate_system
        self._rng: ScopedRNGContext | None = None
        self.corrupt_predictions = corrupt_predictions
        schema = (
            build_vision_detection_schema(
                vocabulary,
                coordinate_system=coordinate_system,
                box_format=box_format,
                input_spec=input_spec,
            )
            if output_schema is None
            else output_schema
        )
        self.validate_output_schema(schema)
        self._output_schema = schema

    @property
    def output_schema(self) -> OutputSchema:
        return self._output_schema

    @property
    def rng_context(self) -> ScopedRNGContext | None:
        return self._rng

    @property
    def input_spec(self) -> VisionInputSpec | None:
        return self._input_spec

    @property
    def requires_input_spec(self) -> bool:
        return self._requires_input_spec

    @property
    def num_classes(self) -> int:
        return self._vocab.num_classes

    @property
    def box_format(self) -> BoxFormat:
        return self._box_format

    @property
    def coordinate_system(self) -> CoordinateSystem:
        return self._coordinate_system

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        self._rng = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        validate_vision_detection_schema(schema)
        if schema.vocabulary != self._vocab:
            raise UVMConfigError("Vocabulary mismatch.")

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        validate_vision_task_model_spec(self, model_spec)

    def validate_predictions(
        self,
        *,
        boxes: BoundingBoxes | torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        image_size: tuple[int, int] | None = None,
        tolerance: float = 0.0,
    ) -> None:
        vocab = self._output_schema.vocabulary
        assert vocab is not None
        validate_detection_outputs(
            boxes=boxes,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            output_schema=self._output_schema,
            box_format=self._box_format,
            coordinate_system=self._coordinate_system,
            image_size=image_size,
            tolerance=tolerance,
        )

    def validate_input_batch(self, images: VisionImageBatch) -> None:
        if self._input_spec is not None:
            self._input_spec.validate_batch(images)

    def move_batch_to_device(
        self, batch: VisionDetectionBatch, device: torch.device
    ) -> VisionDetectionBatch:
        return batch.to(device)

    def train_step(self, model: UVMModule, batch: VisionDetectionBatch) -> TaskStepResult:
        self.validate_input_batch(batch.images)
        batch.validate_against_vocabulary(self._vocab)
        out = model(batch.images.tensor)
        loss = (out ** 2).mean()
        return TaskStepResult(
            loss=loss,
            batch_size=batch.batch_size,
            primary_metric=None,
            metrics={"box_count": float(batch.targets.total_objects)},
            loss_reduction="mean",
        )

    def _decode_batch_predictions(
        self,
        out: torch.Tensor,
        *,
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_img, w_img = image_size
        base_score = float(torch.sigmoid(out.mean()).item())
        if self.corrupt_predictions == "bad_score":
            scores = torch.tensor([1.5], dtype=torch.float32, device=out.device)
        else:
            scores = torch.tensor([base_score], dtype=torch.float32, device=out.device)
        labels = torch.tensor([0], dtype=torch.int64, device=out.device)

        if self.corrupt_predictions == "invalid_geometry":
            # Inverted edge geometry rejected when interpreted under declared box format
            boxes = torch.tensor(
                [[12.0, 10.0, 4.0, 2.0]]
                if self._coordinate_system == CoordinateSystem.ABSOLUTE
                else [[0.8, 0.7, 0.2, 0.3]],
                dtype=torch.float32,
                device=out.device,
            )
            return boxes, scores, labels

        if self.corrupt_predictions == "oob":
            boxes = (
                torch.tensor(
                    [[float(w_img) - 2.0, 2.0, float(w_img) + 4.0, 8.0]],
                    dtype=torch.float32,
                    device=out.device,
                )
                if self._coordinate_system == CoordinateSystem.ABSOLUTE
                else torch.tensor([[0.8, 0.5, 0.6, 0.4]], dtype=torch.float32, device=out.device)
            )
            if self._coordinate_system == CoordinateSystem.ABSOLUTE and (
                self._box_format != BoxFormat.XYXY
            ):
                boxes = torch.tensor(
                    [[float(w_img) - 2.0, 2.0, 6.0, 6.0]], dtype=torch.float32, device=out.device
                )
            elif (
                self._coordinate_system == CoordinateSystem.NORMALIZED
                and self._box_format == BoxFormat.XYXY
            ):
                boxes = torch.tensor(
                    [[0.8, 0.2, 1.2, 0.8]], dtype=torch.float32, device=out.device
                )
            return boxes, scores, labels

        if self._coordinate_system == CoordinateSystem.NORMALIZED:
            xyxy = torch.tensor([[0.1, 0.2, 0.5, 0.6]], dtype=torch.float32, device=out.device)
        else:
            xyxy = torch.tensor(
                [[1.0, 2.0, float(w_img) * 0.5, float(h_img) * 0.5]],
                dtype=torch.float32,
                device=out.device,
            )
        if self._box_format == BoxFormat.XYXY:
            boxes = xyxy
        elif self._box_format == BoxFormat.XYWH:
            boxes = torch.stack(
                (xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]),
                dim=-1,
            )
        else:
            w = xyxy[:, 2] - xyxy[:, 0]
            h = xyxy[:, 3] - xyxy[:, 1]
            boxes = torch.stack((xyxy[:, 0] + 0.5 * w, xyxy[:, 1] + 0.5 * h, w, h), dim=-1)
        return boxes, scores, labels

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[VisionDetectionBatch],
        device: torch.device,
    ) -> TaskEvalResult:
        losses: list[float] = []
        with torch.no_grad():
            for raw in dataloader:
                batch = self.move_batch_to_device(raw, device)
                self.validate_input_batch(batch.images)
                out = model(batch.images.tensor)
                pred_boxes, pred_scores, pred_labels = self._decode_batch_predictions(
                    out, image_size=batch.images.spatial_size
                )
                self.validate_predictions(
                    boxes=pred_boxes,
                    scores=pred_scores,
                    labels=pred_labels,
                    image_size=batch.images.spatial_size,
                )
                losses.append(float((out ** 2).mean().item()))
        mean_loss = sum(losses) / max(1, len(losses))
        return TaskEvalResult(
            loss=mean_loss,
            primary_metric_name="map_50",
            primary_metric_value=0.0,
            metrics={"map_50": 0.0},
        )


@pytest.mark.unit
def test_vision_batches_validation_and_device_transfer(device: torch.device) -> None:
    vocab = ClassVocabulary(("cat", "dog"))
    imgs = VisionImageBatch(
        tensor=torch.rand(2, 3, 16, 16),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).to(device)
    cls_batch = VisionClassificationBatch(
        images=imgs,
        labels=torch.tensor([0, 1], device=device),
        num_classes=2,
    )
    cls_batch.validate_against_vocabulary(vocab)
    assert cls_batch.batch_size == 2
    assert cls_batch.device == device

    with pytest.raises(UVMShapeError):
        VisionClassificationBatch(images=imgs, labels=torch.tensor([0], device=device))
    with pytest.raises(UVMDataValidationError):
        VisionClassificationBatch(
            images=imgs, labels=torch.tensor([0, 2], device=device), num_classes=2
        )
    # Declared num_classes mismatch fails against vocabulary even when labels happen to fit
    cls_mismatch = VisionClassificationBatch(
        images=imgs, labels=torch.tensor([0, 1], device=device), num_classes=4
    )
    with pytest.raises(UVMDataValidationError, match="num_classes=4"):
        cls_mismatch.validate_against_vocabulary(vocab)

    # Post-construction in-place mutation of labels (negative or >= num_classes) MUST fail
    cls_mutable = VisionClassificationBatch(
        images=imgs, labels=torch.tensor([0, 1], device=device), num_classes=2
    )
    cls_mutable.labels[0] = -1
    with pytest.raises(UVMDataValidationError, match="non-negative"):
        cls_mutable.validate_against_vocabulary(vocab)
    cls_mutable.labels[0] = 2
    with pytest.raises(UVMDataValidationError, match="out of range|exceeds"):
        cls_mutable.validate_against_vocabulary(vocab)
    cls_no_nc = VisionClassificationBatch(
        images=imgs, labels=torch.tensor([0, 1], device=device), num_classes=None
    )
    cls_no_nc.labels[1] = 2
    with pytest.raises(UVMDataValidationError, match="exceeds"):
        cls_no_nc.validate_against_vocabulary(vocab)

    det_targets = DetectionBatch.from_annotations(
        [
            DetectionAnnotation.empty(image_size=(16, 16), device=device),
            DetectionAnnotation.from_tensors(
                torch.tensor([[2.0, 2.0, 10.0, 12.0]], device=device),
                torch.tensor([1], device=device),
                image_size=(16, 16),
            ),
        ]
    )
    det_batch = VisionDetectionBatch(images=imgs, targets=det_targets)
    det_batch.validate_against_vocabulary(vocab)
    assert det_batch.batch_size == 2
    assert det_batch.device == device


@pytest.mark.unit
def test_vision_schemas_and_model_spec_integration() -> None:
    vocab = ClassVocabulary(("background", "vehicle"))
    input_spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=ImageNormalization(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        expected_height=16,
        expected_width=16,
    )

    # Classification schema preserves full compatibility with LegacyClassificationTask
    cls_schema = build_vision_classification_schema(vocab, input_spec=input_spec)
    validate_vision_classification_schema(cls_schema)
    legacy_task = LegacyClassificationTask(CrossEntropyLoss(), output_schema=cls_schema)
    assert legacy_task.output_schema == cls_schema
    assert isinstance(legacy_task, SchemaAwareTaskProtocol)
    assert isinstance(legacy_task, RNGScopedTaskProtocol)

    # Detection schema roundtrip + tamper checks
    det_schema = build_vision_detection_schema(vocab, input_spec=input_spec)
    assert det_schema.task_type == VISION_DETECTION_TASK_TYPE
    assert det_schema.fields == VISION_DETECTION_FIELDS
    assert det_schema.units == {"boxes": "pixels"}
    validate_vision_detection_schema(det_schema)
    det_reloaded = OutputSchema.from_dict(det_schema.to_dict())
    validate_vision_detection_schema(det_reloaded)

    spec = ModelSpec(
        architecture_name="dummy_detector",
        architecture_config={"num_classes": 2},
        output_schema=det_schema,
        preprocessing_spec=input_spec.to_preprocessing_spec(),
    )
    validate_vision_model_spec(spec)
    assert extract_vision_input_spec(spec) == input_spec
    assert ModelSpec.from_dict(spec.to_dict()).spec_hash == spec.spec_hash

    # Conflicting preprocessing_spec vs schema.metadata input_spec fails loudly
    other_input = VisionInputSpec(
        channel_semantics=ChannelSemantics.GRAYSCALE,
        num_channels=1,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    conflicting = ModelSpec(
        architecture_name="dummy_detector",
        architecture_config={"num_classes": 2},
        output_schema=det_schema,
        preprocessing_spec=other_input.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="conflicts"):
        validate_vision_model_spec(conflicting)

    # Reserved schema metadata: matching values allowed cleanly alongside custom keys
    cls_match = build_vision_classification_schema(
        vocab,
        input_spec=input_spec,
        metadata={"vision_input_spec": input_spec.to_dict(), "dataset": "toy"},
    )
    assert cls_match.metadata["dataset"] == "toy"
    det_match = build_vision_detection_schema(
        vocab,
        coordinate_system=CoordinateSystem.ABSOLUTE,
        box_format=BoxFormat.XYXY,
        input_spec=input_spec,
        metadata={
            "box_format": "XYXY",
            "coordinate_system": "absolute",
            "vision_input_spec": input_spec.to_dict(),
            "dataset": "toy",
        },
    )
    assert det_match.metadata["dataset"] == "toy"
    assert det_match.metadata["box_format"] == "xyxy"

    # Reserved schema metadata conflicts MUST fail loudly with UVMConfigError
    with pytest.raises(UVMConfigError, match="Conflicting reserved"):
        build_vision_classification_schema(
            vocab,
            input_spec=input_spec,
            metadata={"vision_input_spec": other_input.to_dict()},
        )
    with pytest.raises(UVMConfigError, match="Conflicting reserved"):
        build_vision_detection_schema(
            vocab,
            box_format=BoxFormat.XYXY,
            metadata={"box_format": "cxcywh"},
        )
    with pytest.raises(UVMConfigError, match="Conflicting reserved"):
        build_vision_detection_schema(
            vocab,
            coordinate_system=CoordinateSystem.ABSOLUTE,
            metadata={"coordinate_system": "normalized"},
        )
    with pytest.raises(UVMConfigError, match="Conflicting reserved"):
        build_vision_detection_schema(
            vocab,
            input_spec=input_spec,
            metadata={"vision_input_spec": other_input.to_dict()},
        )
    with pytest.raises(UVMConfigError):
        build_vision_detection_schema(vocab, metadata={"vision_input_spec": "not_a_spec"})

    # validate_vision_detection_schema requires both box_format & coordinate_system metadata
    missing_fmt = OutputSchema(
        task_type=VISION_DETECTION_TASK_TYPE,
        output_kind="bounding_boxes",
        fields=VISION_DETECTION_FIELDS,
        vocabulary=vocab,
        units={"boxes": "pixels"},
        metadata={"coordinate_system": "absolute"},
    )
    with pytest.raises(UVMConfigError, match="box_format"):
        validate_vision_detection_schema(missing_fmt)

    missing_coord = OutputSchema(
        task_type=VISION_DETECTION_TASK_TYPE,
        output_kind="bounding_boxes",
        fields=VISION_DETECTION_FIELDS,
        vocabulary=vocab,
        units={"boxes": "pixels"},
        metadata={"box_format": "xyxy"},
    )
    with pytest.raises(UVMConfigError, match="coordinate_system"):
        validate_vision_detection_schema(missing_coord)

    bad_fmt = OutputSchema(
        task_type=VISION_DETECTION_TASK_TYPE,
        output_kind="bounding_boxes",
        fields=VISION_DETECTION_FIELDS,
        vocabulary=vocab,
        units={"boxes": "pixels"},
        metadata={"box_format": "rotated", "coordinate_system": "absolute"},
    )
    with pytest.raises(UVMConfigError, match="BoxFormat"):
        validate_vision_detection_schema(bad_fmt)

    bad_coord = OutputSchema(
        task_type=VISION_DETECTION_TASK_TYPE,
        output_kind="bounding_boxes",
        fields=VISION_DETECTION_FIELDS,
        vocabulary=vocab,
        units={"boxes": "pixels"},
        metadata={"box_format": "xyxy", "coordinate_system": "polar"},
    )
    with pytest.raises(UVMConfigError, match="CoordinateSystem"):
        validate_vision_detection_schema(bad_coord)

    unit_conflict_abs = OutputSchema(
        task_type=VISION_DETECTION_TASK_TYPE,
        output_kind="bounding_boxes",
        fields=VISION_DETECTION_FIELDS,
        vocabulary=vocab,
        units={"boxes": "normalized"},
        metadata={"box_format": "xyxy", "coordinate_system": "absolute"},
    )
    with pytest.raises(UVMConfigError, match="conflicts"):
        validate_vision_detection_schema(unit_conflict_abs)

    unit_conflict_norm = OutputSchema(
        task_type=VISION_DETECTION_TASK_TYPE,
        output_kind="bounding_boxes",
        fields=VISION_DETECTION_FIELDS,
        vocabulary=vocab,
        units={"boxes": "pixels"},
        metadata={"box_format": "xyxy", "coordinate_system": "normalized"},
    )
    with pytest.raises(UVMConfigError, match="conflicts"):
        validate_vision_detection_schema(unit_conflict_norm)

    # Valid builder combinations across coordinate systems & formats succeed
    for coord in (CoordinateSystem.ABSOLUTE, CoordinateSystem.NORMALIZED):
        for fmt in (BoxFormat.XYXY, BoxFormat.XYWH, BoxFormat.CXCYWH):
            built = build_vision_detection_schema(vocab, coordinate_system=coord, box_format=fmt)
            validate_vision_detection_schema(built)


@pytest.mark.unit
def test_vision_task_protocol_imi3_lifecycle_compatibility(tmp_path: Path) -> None:
    vocab = ClassVocabulary(("box", "circle"))
    input_spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        expected_height=16,
        expected_width=16,
    )
    det_schema = build_vision_detection_schema(vocab, input_spec=input_spec)
    model_spec = ModelSpec(
        architecture_name="tiny_dummy_detector",
        architecture_config={"num_classes": 2},
        output_schema=det_schema,
        preprocessing_spec=input_spec.to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adam", learning_rate=1e-2, batch_size=2, epochs=1, seed=7
        ),
    )

    task = _StubVisionDetectionTask(vocabulary=vocab, input_spec=input_spec)
    assert isinstance(task, TrainableTaskProtocol)
    assert isinstance(task, VisionTaskProtocol)
    assert isinstance(task, VisionDetectionTaskProtocol)
    assert not isinstance(task, VisionClassificationTaskProtocol)
    assert task.task_name == VISION_DETECTION_TASK_TYPE
    assert VISION_CLASSIFICATION_TASK_TYPE == "classification"

    builders = ModelBuilderRegistry(register_builtins=False)

    def _build(spec: ModelSpec, _dev: torch.device | None) -> UVMModule:
        cfg: Mapping[str, Any] = spec.architecture_config
        return _TinyDummyDetector(num_classes=int(cfg["num_classes"]))

    builders.register("tiny_dummy_detector", _build)
    factory = ModelInstanceFactory(tmp_path, builder_registry=builders)

    batch = VisionDetectionBatch(
        images=VisionImageBatch(
            tensor=torch.rand(2, 3, 16, 16),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        ),
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.empty(image_size=(16, 16)),
                DetectionAnnotation.from_tensors(
                    torch.tensor([[1.0, 2.0, 9.0, 12.0]]),
                    torch.tensor([1]),
                    image_size=(16, 16),
                ),
            ]
        ),
    )

    with factory.create(
        model_spec,
        model_id="vision_det_stub",
        task=task,
        device="cpu",
        best_metric_name="val_loss",
        best_metric_mode="min",
    ) as inst:
        inst.train([batch], epochs=1, auto_checkpoint=True)
        eval_res = inst.evaluate([batch], save_record=True)
        assert eval_res.primary_metric_name == "map_50"
        assert inst.last_generation_id == 1

    resume_task = _StubVisionDetectionTask(vocabulary=vocab, input_spec=input_spec)
    with factory.resume("vision_det_stub", selector="last", task=resume_task, device="cpu") as res:
        assert res.last_generation_id == 1
        assert res.current_epoch == 1


@pytest.mark.unit
def test_vision_and_tasks_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    forbidden = (
        "torch.nn",
        "torch.optim",
        "torchvision",
        "timm",
        "ultralytics",
        "uvm.training",
        "uvm.architectures",
        "uvm.instances",
        "uvm.evaluation",
    )
    for subpkg in ("vision", "tasks"):
        pkg_dir = repo_root / "uvm" / subpkg
        for py_file in pkg_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                mod: str | None = None
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod = alias.name
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module
                if mod is None:
                    continue
                for bad in forbidden:
                    assert not mod.startswith(bad), (
                        f"{subpkg}/{py_file.name} imports forbidden {mod}"
                    )
                if subpkg == "vision":
                    assert not mod.startswith("uvm.tasks"), (
                        f"vision/{py_file.name} creates cycle by importing {mod}"
                    )
                    if py_file.name == "metrics.py":
                        assert not mod.startswith("uvm.layers"), (
                            f"vision/metrics.py must not import uvm.layers ({mod})"
                        )
                    if py_file.name == "core.py":
                        for higher in (
                            "uvm.vision.inputs",
                            "uvm.vision.annotations",
                            "uvm.vision.adapters",
                            "uvm.vision.metrics",
                        ):
                            assert not mod.startswith(higher), (
                                f"vision/core.py illegally imports {mod}"
                            )


class _StubClsAdapter:
    adapter_name: str = "stub_cls"

    def __init__(self, spec: VisionInputSpec, vocab: ClassVocabulary) -> None:
        self._spec = spec
        self._vocab = vocab

    @property
    def input_spec(self) -> VisionInputSpec:
        return self._spec

    @property
    def vocabulary(self) -> ClassVocabulary:
        return self._vocab

    def __len__(self) -> int:
        return 1

    def get_sample(self, index: int) -> AdaptedClassificationSample:
        assert index == 0
        img = VisionImage(
            tensor=torch.rand((3, 16, 16)),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
        return AdaptedClassificationSample(image=img, label=1)


class _StubDetAdapter:
    adapter_name: str = "stub_det"

    def __init__(self, spec: VisionInputSpec, vocab: ClassVocabulary) -> None:
        self._spec = spec
        self._vocab = vocab

    @property
    def input_spec(self) -> VisionInputSpec:
        return self._spec

    @property
    def vocabulary(self) -> ClassVocabulary:
        return self._vocab

    def __len__(self) -> int:
        return 1

    def get_sample(self, index: int) -> AdaptedDetectionSample:
        assert index == 0
        img = VisionImage(
            tensor=torch.rand((3, 16, 16)),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
        ann = DetectionAnnotation.from_tensors(
            torch.tensor([[2.0, 2.0, 10.0, 12.0]]),
            torch.tensor([0]),
            image_size=(16, 16),
        )
        return AdaptedDetectionSample(image=img, annotation=ann)


@pytest.mark.unit
def test_vision_adapters_and_output_validators(device: torch.device) -> None:
    vocab = ClassVocabulary(("cat", "dog"))
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        expected_height=16,
        expected_width=16,
    )

    cls_adapter = _StubClsAdapter(spec, vocab)
    assert isinstance(cls_adapter, ClassificationDatasetAdapterProtocol)
    cls_sample = cls_adapter.get_sample(0)
    validate_classification_adapter_sample(cls_sample, input_spec=spec, vocabulary=vocab)

    bad_cls_label = AdaptedClassificationSample(image=cls_sample.image, label=2)
    with pytest.raises(UVMDataValidationError):
        validate_classification_adapter_sample(bad_cls_label, input_spec=spec, vocabulary=vocab)

    det_adapter = _StubDetAdapter(spec, vocab)
    assert isinstance(det_adapter, DetectionDatasetAdapterProtocol)
    det_sample = det_adapter.get_sample(0)
    validate_detection_adapter_sample(det_sample, input_spec=spec, vocabulary=vocab)

    # Spatial mismatch between image and detection annotation fails
    with pytest.raises(UVMShapeError):
        AdaptedDetectionSample(
            image=det_sample.image,
            annotation=DetectionAnnotation.empty(image_size=(32, 32)),
        )

    # Output validators for classification logits & detection outputs
    valid_logits = torch.randn((2, 2), dtype=torch.float32, device=device)
    validate_classification_logits(
        valid_logits, expected_batch_size=2, expected_num_classes=2, expected_device=device
    )
    with pytest.raises(UVMShapeError):
        validate_classification_logits(valid_logits, expected_batch_size=2, expected_num_classes=3)

    det_boxes = BoundingBoxes(
        torch.tensor([[1.0, 1.0, 8.0, 8.0]], dtype=torch.float32, device=device),
        image_size=(16, 16),
    )
    validate_detection_outputs(
        boxes=det_boxes,
        scores=torch.tensor([0.9], dtype=torch.float32, device=device),
        labels=torch.tensor([1], dtype=torch.int64, device=device),
        vocabulary=vocab,
    )
    with pytest.raises(UVMDataValidationError):
        validate_detection_outputs(
            boxes=det_boxes,
            scores=torch.tensor([1.2], dtype=torch.float32, device=device),
            labels=torch.tensor([1], dtype=torch.int64, device=device),
            vocabulary=vocab,
        )
    with pytest.raises(UVMDataValidationError):
        validate_detection_outputs(
            boxes=det_boxes,
            scores=torch.tensor([0.8], dtype=torch.float32, device=device),
            labels=torch.tensor([2], dtype=torch.int64, device=device),
            vocabulary=vocab,
        )


@pytest.mark.unit
def test_detection_output_format_and_coordinate_contract_enforcement() -> None:
    vocab = ClassVocabulary(("box", "circle"))
    norm_cxcywh_schema = build_vision_detection_schema(
        vocab,
        coordinate_system=CoordinateSystem.NORMALIZED,
        box_format=BoxFormat.CXCYWH,
    )
    abs_xyxy_schema = build_vision_detection_schema(
        vocab,
        coordinate_system=CoordinateSystem.ABSOLUTE,
        box_format=BoxFormat.XYXY,
    )
    assert parse_detection_schema_box_contract(norm_cxcywh_schema) == (
        BoxFormat.CXCYWH,
        CoordinateSystem.NORMALIZED,
    )

    scores = torch.tensor([0.9], dtype=torch.float32)
    labels = torch.tensor([1], dtype=torch.int64)

    # Raw external tensor in declared CXCYWH normalized contract passes even with image_size=None
    raw_norm_cxcywh = torch.tensor([[0.5, 0.5, 0.4, 0.4]], dtype=torch.float32)
    validate_detection_outputs(
        boxes=raw_norm_cxcywh,
        scores=scores,
        labels=labels,
        vocabulary=vocab,
        output_schema=norm_cxcywh_schema,
    )

    # Normalized boxes exceeding [0, 1] fail loudly without clamping (even when image_size=None)
    raw_oob_norm = torch.tensor([[0.8, 0.5, 0.6, 0.4]], dtype=torch.float32)
    with pytest.raises(UVMDataValidationError, match="outside valid canvas bounds"):
        validate_detection_outputs(
            boxes=raw_oob_norm,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            output_schema=norm_cxcywh_schema,
        )

    # Raw absolute boxes check [0, W] x [0, H] when image_size is supplied, and reject negative
    raw_abs_xywh = torch.tensor([[2.0, 3.0, 6.0, 5.0]], dtype=torch.float32)
    validate_detection_outputs(
        boxes=raw_abs_xywh,
        scores=scores,
        labels=labels,
        vocabulary=vocab,
        box_format=BoxFormat.XYWH,
        coordinate_system=CoordinateSystem.ABSOLUTE,
        image_size=(16, 16),
    )
    with pytest.raises(UVMDataValidationError, match="outside valid canvas bounds"):
        validate_detection_outputs(
            boxes=torch.tensor([[12.0, 3.0, 6.0, 5.0]], dtype=torch.float32),
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            box_format=BoxFormat.XYWH,
            coordinate_system=CoordinateSystem.ABSOLUTE,
            image_size=(16, 16),
        )
    with pytest.raises(UVMDataValidationError, match="outside valid canvas bounds"):
        validate_detection_outputs(
            boxes=torch.tensor([[-1.0, 3.0, 6.0, 5.0]], dtype=torch.float32),
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            box_format=BoxFormat.XYWH,
            coordinate_system=CoordinateSystem.ABSOLUTE,
        )

    # Missing or conflicting format/coordinate declarations fail loudly with UVMConfigError
    with pytest.raises(UVMConfigError, match="box_format"):
        validate_detection_outputs(
            boxes=raw_norm_cxcywh,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
        )
    with pytest.raises(UVMConfigError, match="conflicts with OutputSchema box_format"):
        validate_detection_outputs(
            boxes=raw_norm_cxcywh,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            output_schema=norm_cxcywh_schema,
            box_format=BoxFormat.XYXY,
        )
    with pytest.raises(UVMConfigError, match="conflicts with OutputSchema coordinate_system"):
        validate_detection_outputs(
            boxes=raw_norm_cxcywh,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            output_schema=norm_cxcywh_schema,
            coordinate_system=CoordinateSystem.ABSOLUTE,
        )

    # Canonical BoundingBoxes (XYXY, ABSOLUTE) rejects mismatched schema format/coords/size
    abs_boxes = BoundingBoxes(
        torch.tensor([[1.0, 2.0, 9.0, 10.0]], dtype=torch.float32),
        image_size=(16, 16),
        coordinate_system=CoordinateSystem.ABSOLUTE,
    )
    validate_detection_outputs(
        boxes=abs_boxes,
        scores=scores,
        labels=labels,
        vocabulary=vocab,
        output_schema=abs_xyxy_schema,
        image_size=(16, 16),
    )
    with pytest.raises(UVMConfigError, match="canonical 'xyxy' format"):
        validate_detection_outputs(
            boxes=abs_boxes,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            output_schema=norm_cxcywh_schema,
        )
    with pytest.raises(UVMConfigError, match="coordinate_system"):
        validate_detection_outputs(
            boxes=abs_boxes,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            output_schema=build_vision_detection_schema(
                vocab,
                coordinate_system=CoordinateSystem.NORMALIZED,
                box_format=BoxFormat.XYXY,
            ),
        )
    with pytest.raises(UVMShapeError, match="image_size"):
        validate_detection_outputs(
            boxes=abs_boxes,
            scores=scores,
            labels=labels,
            vocabulary=vocab,
            output_schema=abs_xyxy_schema,
            image_size=(32, 32),
        )
    with pytest.raises(UVMConfigError, match="vocabulary conflicts"):
        validate_detection_outputs(
            boxes=abs_boxes,
            scores=scores,
            labels=labels,
            vocabulary=ClassVocabulary(("other", "cls")),
            output_schema=abs_xyxy_schema,
        )

    # Canonicalize external CXCYWH/NORMALIZED -> canonical XYXY & back (preserving autograd)
    grad_cxcywh = torch.tensor(
        [[0.5, 0.5, 0.4, 0.2]], dtype=torch.float32, requires_grad=True
    )
    canonical_xyxy = canonicalize_detection_boxes(
        grad_cxcywh,
        output_schema=norm_cxcywh_schema,
    )
    assert canonical_xyxy.dtype == torch.float32
    assert canonical_xyxy.requires_grad is True
    assert torch.allclose(canonical_xyxy, torch.tensor([[0.3, 0.4, 0.7, 0.6]]))
    canonical_xyxy.sum().backward()
    assert grad_cxcywh.grad is not None

    norm_bb = BoundingBoxes(
        canonical_xyxy.detach(),
        image_size=(16, 16),
        coordinate_system=CoordinateSystem.NORMALIZED,
    )
    exported_cxcywh = format_detection_boxes(norm_bb, output_schema=norm_cxcywh_schema)
    assert torch.allclose(exported_cxcywh, grad_cxcywh.detach())
    with pytest.raises(UVMConfigError, match="coordinate_system"):
        format_detection_boxes(abs_boxes, output_schema=norm_cxcywh_schema)


@pytest.mark.unit
def test_vision_task_model_spec_input_contract_matrix() -> None:
    vocab = ClassVocabulary(("obj", "bg"))
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        expected_height=16,
        expected_width=16,
    )
    schema_with_input = build_vision_detection_schema(vocab, input_spec=spec)
    schema_no_input = build_vision_detection_schema(vocab, input_spec=None)

    ms_with_input = ModelSpec(
        architecture_name="tiny_dummy_detector",
        architecture_config={"num_classes": 2},
        output_schema=schema_with_input,
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    ms_no_input = ModelSpec(
        architecture_name="tiny_dummy_detector",
        architecture_config={"num_classes": 2},
        output_schema=schema_no_input,
    )

    # Required task (requires_input_spec=True): only (task has spec, ModelSpec has spec) passes
    req_task = _StubVisionDetectionTask(vocabulary=vocab, input_spec=spec)
    validate_vision_task_model_spec(req_task, ms_with_input)
    with pytest.raises(UVMConfigError, match="missing required VisionInputSpec"):
        validate_vision_task_model_spec(req_task, ms_no_input)

    req_task_none = _StubVisionDetectionTask(vocabulary=vocab, input_spec=None)
    with pytest.raises(UVMConfigError, match="input_spec=None"):
        validate_vision_task_model_spec(req_task_none, ms_with_input)
    with pytest.raises(UVMConfigError, match="requires_input_spec=True"):
        validate_vision_task_model_spec(req_task_none, ms_no_input)

    # Explicit optional-input task (requires_input_spec=False): (None, None) & (S, S) allowed;
    # one-sided partial contracts still fail loudly
    opt_task_none = _StubVisionDetectionTask(
        vocabulary=vocab, input_spec=None, requires_input_spec=False
    )
    validate_vision_task_model_spec(opt_task_none, ms_no_input)
    with pytest.raises(UVMConfigError, match="input_spec=None"):
        validate_vision_task_model_spec(opt_task_none, ms_with_input)

    opt_task_with = _StubVisionDetectionTask(
        vocabulary=vocab, input_spec=spec, requires_input_spec=False
    )
    validate_vision_task_model_spec(opt_task_with, ms_with_input)
    with pytest.raises(UVMConfigError, match="missing required VisionInputSpec"):
        validate_vision_task_model_spec(opt_task_with, ms_no_input)


@pytest.mark.unit
def test_detection_output_edge_cases_and_task_box_contract() -> None:
    vocab = ClassVocabulary(("box", "circle"))
    input_spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        expected_height=16,
        expected_width=16,
    )
    det_schema_abs_xywh = build_vision_detection_schema(
        vocab,
        coordinate_system=CoordinateSystem.ABSOLUTE,
        box_format=BoxFormat.XYWH,
        input_spec=input_spec,
    )
    det_schema_abs_xyxy = build_vision_detection_schema(
        vocab,
        coordinate_system=CoordinateSystem.ABSOLUTE,
        box_format=BoxFormat.XYXY,
        input_spec=input_spec,
    )
    det_schema_norm_xyxy = build_vision_detection_schema(
        vocab,
        coordinate_system=CoordinateSystem.NORMALIZED,
        box_format=BoxFormat.XYXY,
        input_spec=input_spec,
    )

    valid_scores = torch.tensor([0.5], dtype=torch.float32)
    valid_labels = torch.tensor([1], dtype=torch.int64)
    valid_boxes = torch.tensor([[1.0, 2.0, 8.0, 10.0]], dtype=torch.float32)

    # 1. Raw box invalid shapes, dtypes, and non-tensor container
    for bad_shape in (
        torch.tensor([1.0, 2.0, 3.0, 4.0]),
        torch.zeros((1, 1, 4), dtype=torch.float32),
        torch.zeros((2, 3), dtype=torch.float32),
    ):
        with pytest.raises(UVMShapeError):
            validate_detection_outputs(
                boxes=bad_shape,
                scores=torch.zeros((bad_shape.shape[0],), dtype=torch.float32)
                if bad_shape.ndim == 2
                else valid_scores,
                labels=torch.zeros((bad_shape.shape[0],), dtype=torch.int64)
                if bad_shape.ndim == 2
                else valid_labels,
                vocabulary=vocab,
                output_schema=det_schema_abs_xyxy,
            )
    for bad_box_dt in (torch.int64, torch.bool):
        with pytest.raises(UVMDataValidationError):
            validate_detection_outputs(
                boxes=torch.tensor([[1, 2, 4, 5]], dtype=bad_box_dt),
                scores=valid_scores,
                labels=valid_labels,
                vocabulary=vocab,
                output_schema=det_schema_abs_xyxy,
            )
    with pytest.raises(UVMConfigError, match="BoundingBoxes or torch.Tensor"):
        validate_detection_outputs(
            boxes=[[1.0, 2.0, 4.0, 5.0]],  # type: ignore[arg-type]
            scores=valid_scores,
            labels=valid_labels,
            vocabulary=vocab,
            output_schema=det_schema_abs_xyxy,
        )

    # 2. Invalid scores & labels (rank, length, dtype, NaN/Inf, negative, out-of-range)
    for bad_scores in (
        torch.tensor([[0.5]], dtype=torch.float32),
        torch.tensor([0.2, 0.8], dtype=torch.float32),
    ):
        with pytest.raises(UVMShapeError):
            validate_detection_outputs(
                boxes=valid_boxes,
                scores=bad_scores,
                labels=valid_labels,
                vocabulary=vocab,
                output_schema=det_schema_abs_xyxy,
            )
    with pytest.raises(UVMDataValidationError, match="floating-point"):
        validate_detection_outputs(
            boxes=valid_boxes,
            scores=torch.tensor([1], dtype=torch.int64),
            labels=valid_labels,
            vocabulary=vocab,
            output_schema=det_schema_abs_xyxy,
        )
    for nonfinite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(UVMNumericalError):
            validate_detection_outputs(
                boxes=valid_boxes,
                scores=torch.tensor([nonfinite], dtype=torch.float32),
                labels=valid_labels,
                vocabulary=vocab,
                output_schema=det_schema_abs_xyxy,
            )
        with pytest.raises(UVMNumericalError):
            validate_detection_outputs(
                boxes=torch.tensor([[1.0, 2.0, nonfinite, 5.0]], dtype=torch.float32),
                scores=valid_scores,
                labels=valid_labels,
                vocabulary=vocab,
                output_schema=det_schema_abs_xyxy,
            )
    with pytest.raises(UVMDataValidationError):
        validate_detection_outputs(
            boxes=valid_boxes,
            scores=torch.tensor([-0.01], dtype=torch.float32),
            labels=valid_labels,
            vocabulary=vocab,
            output_schema=det_schema_abs_xyxy,
        )
    for bad_labels in (
        torch.tensor([[0]], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
    ):
        with pytest.raises(UVMShapeError):
            validate_detection_outputs(
                boxes=valid_boxes,
                scores=valid_scores,
                labels=bad_labels,
                vocabulary=vocab,
                output_schema=det_schema_abs_xyxy,
            )
    for bad_lbl_dt in (torch.bool, torch.float32):
        with pytest.raises(UVMDataValidationError, match="integer dtype"):
            validate_detection_outputs(
                boxes=valid_boxes,
                scores=valid_scores,
                labels=torch.tensor([1], dtype=bad_lbl_dt),
                vocabulary=vocab,
                output_schema=det_schema_abs_xyxy,
            )
    with pytest.raises(UVMDataValidationError):
        validate_detection_outputs(
            boxes=valid_boxes,
            scores=valid_scores,
            labels=torch.tensor([-1], dtype=torch.int64),
            vocabulary=vocab,
            output_schema=det_schema_abs_xyxy,
        )

    # 3. Exact boundary scores 0.0 and 1.0 + non-mutation of accepted & rejected caller tensors
    two_boxes = torch.tensor([[1.0, 2.0, 8.0, 10.0], [2.0, 3.0, 6.0, 9.0]], dtype=torch.float32)
    boundary_scores = torch.tensor([0.0, 1.0], dtype=torch.float32)
    two_labels = torch.tensor([0, 1], dtype=torch.int64)
    two_boxes_ref, scores_ref, labels_ref = (
        two_boxes.clone(),
        boundary_scores.clone(),
        two_labels.clone(),
    )
    validate_detection_outputs(
        boxes=two_boxes,
        scores=boundary_scores,
        labels=two_labels,
        vocabulary=vocab,
        output_schema=det_schema_abs_xyxy,
        image_size=(16, 16),
    )
    assert torch.equal(two_boxes, two_boxes_ref)
    assert torch.equal(boundary_scores, scores_ref)
    assert torch.equal(two_labels, labels_ref)

    oob_raw = torch.tensor([[0.9, 0.5, 1.2, 0.8]], dtype=torch.float32)
    oob_ref = oob_raw.clone()
    with pytest.raises(UVMDataValidationError):
        validate_detection_outputs(
            boxes=oob_raw,
            scores=valid_scores,
            labels=valid_labels,
            vocabulary=vocab,
            output_schema=det_schema_norm_xyxy,
        )
    assert torch.equal(oob_raw, oob_ref)

    # 4. Empty detections (raw & BoundingBoxes.empty) across validate/canonicalize/format
    empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
    empty_scores = torch.zeros((0,), dtype=torch.float32)
    empty_labels = torch.zeros((0,), dtype=torch.int64)
    validate_detection_outputs(
        boxes=empty_boxes,
        scores=empty_scores,
        labels=empty_labels,
        vocabulary=vocab,
        output_schema=det_schema_abs_xywh,
        image_size=(16, 16),
    )
    empty_bb = BoundingBoxes.empty(image_size=(16, 16), coordinate_system=CoordinateSystem.ABSOLUTE)
    validate_detection_outputs(
        boxes=empty_bb,
        scores=empty_scores,
        labels=empty_labels,
        vocabulary=vocab,
        output_schema=det_schema_abs_xyxy,
        image_size=(16, 16),
    )
    assert canonicalize_detection_boxes(empty_boxes, output_schema=det_schema_abs_xywh).shape == (
        0,
        4,
    )
    assert format_detection_boxes(empty_bb, output_schema=det_schema_abs_xywh).shape == (0, 4)

    # 5. XYWH canonicalization & formatting roundtrip
    raw_xywh = torch.tensor([[2.0, 4.0, 6.0, 8.0]], dtype=torch.float32)
    canon_xyxy = canonicalize_detection_boxes(
        raw_xywh, output_schema=det_schema_abs_xywh, image_size=(16, 16)
    )
    assert torch.allclose(canon_xyxy, torch.tensor([[2.0, 4.0, 8.0, 12.0]]))
    formatted_xywh = format_detection_boxes(
        BoundingBoxes(canon_xyxy, image_size=(16, 16)),
        output_schema=det_schema_abs_xywh,
    )
    assert torch.allclose(formatted_xywh, raw_xywh)

    # 6. Invalid detection schema rejection & tampered hash
    cls_schema = build_vision_classification_schema(vocab, input_spec=input_spec)
    with pytest.raises(UVMConfigError, match="task_type"):
        parse_detection_schema_box_contract(cls_schema)
    tampered_schema = build_vision_detection_schema(vocab, input_spec=input_spec)
    object.__setattr__(tampered_schema, "schema_hash", "0" * 64)
    with pytest.raises(UVMConfigError, match="hash integrity"):
        validate_detection_outputs(
            boxes=valid_boxes,
            scores=valid_scores,
            labels=valid_labels,
            vocabulary=vocab,
            output_schema=tampered_schema,
        )

    # 7. Task vs ModelSpec box_format & coordinate_system mismatch check
    det_task = _StubVisionDetectionTask(
        vocabulary=vocab,
        input_spec=input_spec,
        box_format=BoxFormat.XYXY,
        coordinate_system=CoordinateSystem.ABSOLUTE,
    )
    ms_xywh = ModelSpec(
        architecture_name="tiny_dummy_detector",
        architecture_config={"num_classes": 2},
        output_schema=det_schema_abs_xywh,
        preprocessing_spec=input_spec.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="box_format"):
        validate_vision_task_model_spec(det_task, ms_xywh)

    ms_norm = ModelSpec(
        architecture_name="tiny_dummy_detector",
        architecture_config={"num_classes": 2},
        output_schema=det_schema_norm_xyxy,
        preprocessing_spec=input_spec.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="coordinate_system"):
        validate_vision_task_model_spec(det_task, ms_norm)


@pytest.mark.unit
@pytest.mark.cuda
def test_detection_outputs_device_mismatch_cuda() -> None:
    if not is_cuda_available():
        pytest.skip("CUDA device unavailable on host")
    vocab = ClassVocabulary(("box", "circle"))
    schema = build_vision_detection_schema(vocab)
    cpu_boxes = torch.tensor([[1.0, 2.0, 6.0, 8.0]], dtype=torch.float32, device="cpu")
    cuda_scores = torch.tensor([0.8], dtype=torch.float32, device="cuda")
    cpu_labels = torch.tensor([1], dtype=torch.int64, device="cpu")
    with pytest.raises(UVMDeviceError):
        validate_detection_outputs(
            boxes=cpu_boxes,
            scores=cuda_scores,
            labels=cpu_labels,
            vocabulary=vocab,
            output_schema=schema,
        )
