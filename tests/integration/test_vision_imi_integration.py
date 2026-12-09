"""Integration tests linking Vision contracts with UVM Backbone, Trainer, and IMI-3."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import torch

from uvm.architectures import UVMBackbone, UVMBackboneConfig
from uvm.core.contracts import TaskEvalResult, TaskStepResult, TrainableTaskProtocol
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.module import UVMModule
from uvm.core.reproducibility import ScopedRNGContext
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import ModelSpec, PreprocessingSpec, TrainingSpec
from uvm.evaluation import LegacyClassificationTask
from uvm.instances import ModelBuilderRegistry, ModelInstanceFactory
from uvm.instances.evaluations import list_evaluation_records
from uvm.layers import Conv2d, CrossEntropyLoss, Flatten, Linear
from uvm.tasks import (
    VISION_CLASSIFICATION_TASK_TYPE,
    VISION_DETECTION_TASK_TYPE,
    VisionClassificationBatch,
    VisionClassificationTaskProtocol,
    VisionDetectionBatch,
    VisionDetectionTaskProtocol,
    build_vision_classification_schema,
    build_vision_detection_schema,
    validate_classification_logits,
    validate_detection_outputs,
    validate_vision_classification_schema,
    validate_vision_detection_schema,
    validate_vision_model_spec,
    validate_vision_task_model_spec,
)
from uvm.vision import (
    BoundingBoxes,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    DetectionAnnotation,
    DetectionBatch,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionImageBatch,
    VisionInputSpec,
)


class _BackboneVisionClassifier(UVMModule):
    """Minimal vision classifier composing UVMBackbone for end-to-end IMI integration."""

    def __init__(self, num_classes: int, device: torch.device | None = None) -> None:
        super().__init__()
        cfg = UVMBackboneConfig(preset="micro", in_channels=3, out_indices=(5,))
        self.backbone = UVMBackbone(cfg, device=device)
        out_ch = self.backbone.out_channels["C5"]
        # 64x64 input at stage C5 (stride 32) yields 2x2; kernel_size=2 reduces to 1x1
        self.proj = Conv2d(out_ch, 16, kernel_size=2)
        self.flat = Flatten()
        self.head = Linear(16, num_classes)
        self.num_classes = num_classes
        if device is not None:
            self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)["C5"]
        return self.head(self.flat(self.proj(feats)))


class _IntegratedVisionClassificationTask:
    """Task implementing VisionClassificationTaskProtocol over VisionClassificationBatch."""

    task_name: str = VISION_CLASSIFICATION_TASK_TYPE

    def __init__(
        self,
        *,
        vocabulary: ClassVocabulary,
        input_spec: VisionInputSpec | None,
        requires_input_spec: bool = True,
        output_schema: OutputSchema | None = None,
    ) -> None:
        self._vocab = vocabulary
        self._input_spec = input_spec
        self._requires_input_spec = requires_input_spec
        self._criterion = CrossEntropyLoss()
        self._rng: ScopedRNGContext | None = None
        schema = (
            build_vision_classification_schema(vocabulary, input_spec=input_spec)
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

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        self._rng = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        validate_vision_classification_schema(schema)
        if schema.vocabulary != self._vocab:
            raise UVMConfigError("Task vocabulary mismatches OutputSchema vocabulary.")

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        validate_vision_task_model_spec(self, model_spec)

    def validate_input_batch(self, images: VisionImageBatch) -> None:
        if self._input_spec is not None:
            self._input_spec.validate_batch(images)

    def move_batch_to_device(
        self, batch: VisionClassificationBatch, device: torch.device
    ) -> VisionClassificationBatch:
        return batch.to(device)

    def predict_logits(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        self.validate_input_batch(images)
        nchw = images.to_nchw()
        logits = model(nchw.tensor)
        return validate_classification_logits(
            logits,
            expected_batch_size=images.batch_size,
            expected_num_classes=self._vocab.num_classes,
            expected_device=images.device,
        )

    def train_step(self, model: UVMModule, batch: VisionClassificationBatch) -> TaskStepResult:
        batch.validate_against_vocabulary(self._vocab)
        logits = self.predict_logits(model, batch.images)
        loss = self._criterion(logits, batch.labels)
        with torch.no_grad():
            acc = float((logits.argmax(dim=1) == batch.labels).float().mean().item())
        return TaskStepResult(
            loss=loss,
            batch_size=batch.batch_size,
            primary_metric=acc,
            metrics={"accuracy": acc},
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[VisionClassificationBatch],
        device: torch.device,
    ) -> TaskEvalResult:
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        with torch.no_grad():
            for raw_batch in dataloader:
                batch = self.move_batch_to_device(raw_batch, device)
                batch.validate_against_vocabulary(self._vocab)
                logits = self.predict_logits(model, batch.images)
                loss = float(self._criterion(logits, batch.labels).item())
                total_loss += loss * batch.batch_size
                total_correct += int((logits.argmax(dim=1) == batch.labels).sum().item())
                total_samples += batch.batch_size
        mean_loss = total_loss / max(1, total_samples)
        acc = total_correct / max(1, total_samples)
        return TaskEvalResult(
            loss=mean_loss,
            primary_metric_name="accuracy",
            primary_metric_value=acc,
            metrics={"accuracy": acc},
        )


@pytest.mark.integration
def test_vision_classification_backbone_trainer_and_imi_roundtrip(
    tmp_path: Path,
    device: torch.device,
) -> None:
    vocab = ClassVocabulary(("square", "circle", "triangle"))
    norm = ImageNormalization(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    input_spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        layout=ImageLayout.NCHW,
        normalization=norm,
        expected_height=64,
        expected_width=64,
        size_divisibility=32,
    )
    schema = build_vision_classification_schema(vocab, input_spec=input_spec)
    model_spec = ModelSpec(
        architecture_name="vision_backbone_cls",
        architecture_config={"num_classes": 3},
        output_schema=schema,
        preprocessing_spec=input_spec.to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw", learning_rate=1e-2, batch_size=4, epochs=2, seed=11
        ),
    )
    validate_vision_model_spec(model_spec)

    # Confirm schema also satisfies LegacyClassificationTask
    legacy_compat = LegacyClassificationTask(CrossEntropyLoss(), output_schema=schema)
    assert legacy_compat.output_schema == schema

    task = _IntegratedVisionClassificationTask(vocabulary=vocab, input_spec=input_spec)
    assert isinstance(task, TrainableTaskProtocol)
    assert isinstance(task, VisionClassificationTaskProtocol)

    builders = ModelBuilderRegistry(register_builtins=False)

    def _build(spec: ModelSpec, dev: torch.device | None) -> UVMModule:
        cfg: dict[str, Any] = dict(spec.architecture_config)
        return _BackboneVisionClassifier(num_classes=int(cfg["num_classes"]), device=dev)

    builders.register("vision_backbone_cls", _build)
    factory = ModelInstanceFactory(tmp_path, builder_registry=builders)

    raw_imgs = VisionImageBatch(
        tensor=torch.rand((4, 3, 64, 64)),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).normalize(norm)
    batch = VisionClassificationBatch(
        images=raw_imgs,
        labels=torch.tensor([0, 1, 2, 1], dtype=torch.int64),
        num_classes=3,
    )

    # Compatible task + ModelSpec works via normal factory path (no manual validation needed)
    with factory.create(
        model_spec,
        model_id="vision_cls_int",
        task=task,
        device=device,
        best_metric_name="val_loss",
        best_metric_mode="min",
    ) as inst:
        history = inst.train([batch], epochs=2, auto_checkpoint=True)
        assert len(history) == 2
        eval_res = inst.evaluate([batch], save_record=True)
        assert eval_res.primary_metric_name == "accuracy"
        assert inst.last_generation_id == 1

    resume_task = _IntegratedVisionClassificationTask(vocabulary=vocab, input_spec=input_spec)
    with factory.resume(
        "vision_cls_int", selector="last", task=resume_task, device=device
    ) as resumed:
        assert resumed.last_generation_id == 1
        assert resumed.current_epoch == 2

    with pytest.raises(UVMConfigError, match="legacy classification fallback is disabled"):
        factory.load_for_evaluation("vision_cls_int", selector="last", device=device)

    eval_task = _IntegratedVisionClassificationTask(vocabulary=vocab, input_spec=input_spec)
    with factory.load_for_evaluation(
        "vision_cls_int", selector="last", task=eval_task, device=device
    ) as ro:
        assert ro.read_only is True
        assert ro.task is eval_task
        ro_logits = ro(raw_imgs.to(device).tensor)
        assert ro_logits.shape == (4, 3)


@pytest.mark.integration
def test_factory_enforces_vision_input_spec_and_preserves_non_vision_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab = ClassVocabulary(("a", "b", "c"))
    norm_rgb = ImageNormalization(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    spec_rgb = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        layout=ImageLayout.NCHW,
        normalization=norm_rgb,
        expected_height=64,
        expected_width=64,
        size_divisibility=32,
    )
    spec_gray = VisionInputSpec(
        channel_semantics=ChannelSemantics.GRAYSCALE,
        num_channels=1,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
        expected_height=64,
        expected_width=64,
    )
    spec_nhwc = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        layout=ImageLayout.NHWC,
        normalization=norm_rgb,
        expected_height=64,
        expected_width=64,
    )
    norm_diff = ImageNormalization(mean=(0.2, 0.2, 0.2), std=(0.3, 0.3, 0.3))
    spec_diff_norm = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        layout=ImageLayout.NCHW,
        normalization=norm_diff,
        expected_height=64,
        expected_width=64,
        size_divisibility=32,
    )

    schema_rgb = build_vision_classification_schema(vocab, input_spec=spec_rgb)
    model_spec_rgb = ModelSpec(
        architecture_name="vision_backbone_cls",
        architecture_config={"num_classes": 3},
        output_schema=schema_rgb,
        preprocessing_spec=spec_rgb.to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw", learning_rate=1e-2, batch_size=2, epochs=1, seed=3
        ),
    )

    builders = ModelBuilderRegistry(register_builtins=False)

    def _build(_spec: ModelSpec, dev: torch.device | None) -> UVMModule:
        return _BackboneVisionClassifier(num_classes=3, device=dev)

    builders.register("vision_backbone_cls", _build)
    factory = ModelInstanceFactory(tmp_path, builder_registry=builders)

    # Incompatible task specs must fail automatically in factory.create() BEFORE dir creation
    for idx, bad_input in enumerate((spec_gray, spec_nhwc, spec_diff_norm)):
        bad_task = _IntegratedVisionClassificationTask(vocabulary=vocab, input_spec=bad_input)
        bad_id = f"bad_create_{idx}"
        with pytest.raises(UVMConfigError, match="incompatible"):
            factory.create(model_spec_rgb, model_id=bad_id, task=bad_task, device="cpu")
        assert not (tmp_path / bad_id).exists()

    # Unsupported PreprocessingSpec version / non-empty steps rejected in factory.create()
    bad_ver_spec = ModelSpec(
        architecture_name="vision_backbone_cls",
        architecture_config={"num_classes": 3},
        output_schema=build_vision_classification_schema(vocab),
        preprocessing_spec=PreprocessingSpec(
            name="uvm_vision_input", version=2, params=spec_rgb.to_dict()
        ),
    )
    ok_task = _IntegratedVisionClassificationTask(vocabulary=vocab, input_spec=spec_rgb)
    with pytest.raises(UVMConfigError, match="version 2"):
        factory.create(bad_ver_spec, model_id="bad_preproc_ver", task=ok_task, device="cpu")
    assert not (tmp_path / "bad_preproc_ver").exists()

    # Create valid instance & checkpoint, then verify resume/eval/record_evaluation enforce check
    raw_imgs = VisionImageBatch(
        tensor=torch.rand((2, 3, 64, 64)),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).normalize(norm_rgb)
    valid_batch = VisionClassificationBatch(
        images=raw_imgs, labels=torch.tensor([0, 2], dtype=torch.int64), num_classes=3
    )
    with factory.create(
        model_spec_rgb, model_id="valid_rgb_ws", task=ok_task, device="cpu"
    ) as inst:
        inst.train([valid_batch], epochs=1, auto_checkpoint=True)

    for bad_input in (spec_gray, spec_nhwc, spec_diff_norm):
        bad_task = _IntegratedVisionClassificationTask(vocabulary=vocab, input_spec=bad_input)
        with pytest.raises(UVMConfigError, match="incompatible"):
            factory.resume("valid_rgb_ws", selector="last", task=bad_task, device="cpu")
        with pytest.raises(UVMConfigError, match="incompatible"):
            factory.load_for_evaluation(
                "valid_rgb_ws", selector="last", task=bad_task, device="cpu"
            )
        with pytest.raises(UVMConfigError, match="incompatible"):
            factory.record_evaluation(
                "valid_rgb_ws", [valid_batch], selector="last", task=bad_task, device="cpu"
            )

    # Valid resume, load_for_evaluation, and record_evaluation succeed
    with factory.load_for_evaluation(
        "valid_rgb_ws", selector="last", task=ok_task, device="cpu"
    ) as ro:
        assert ro(raw_imgs.tensor).shape == (2, 3)

    # Non-Vision classification (task=None) & custom non-Vision task without validate_model_spec
    mnist_spec = ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"in_channels": 1, "num_classes": 10, "base_channels": 8},
        output_schema=OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=ClassVocabulary(tuple(str(i) for i in range(10))),
        ),
    )
    default_factory = ModelInstanceFactory(tmp_path / "non_vision")
    with default_factory.create(mnist_spec, model_id="non_vision_cls", device="cpu") as nv_inst:
        assert isinstance(nv_inst.task, LegacyClassificationTask)
        assert nv_inst.task.task_name == "classification"

    class _NoModelSpecAwareLegacyTask:
        task_name: str = "classification"

        def move_batch_to_device(self, batch: Any, device: torch.device) -> Any:
            return batch

        def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
            return TaskStepResult(loss=torch.tensor(0.0), batch_size=1)

        def evaluate(
            self, model: UVMModule, dataloader: Iterable[Any], device: torch.device
        ) -> TaskEvalResult:
            return TaskEvalResult(loss=0.0, primary_metric_name="acc", primary_metric_value=1.0)

    legacy_custom = _NoModelSpecAwareLegacyTask()
    assert not hasattr(legacy_custom, "validate_model_spec")
    with default_factory.create(
        mnist_spec, model_id="non_vision_custom", task=legacy_custom, device="cpu"
    ) as nv_custom:
        assert nv_custom.task is legacy_custom

    # Vision ModelSpec MUST reject custom task missing validate_model_spec across lifecycle paths
    for bad_ws, spec_to_test in (
        ("no_vspec_preproc", model_spec_rgb),
        (
            "no_vspec_meta",
            ModelSpec(
                architecture_name="vision_backbone_cls",
                architecture_config={"num_classes": 3},
                output_schema=build_vision_classification_schema(vocab, input_spec=spec_rgb),
                preprocessing_spec=None,
            ),
        ),
    ):
        with pytest.raises(UVMConfigError, match="ModelSpecAwareTaskProtocol"):
            factory.create(spec_to_test, model_id=bad_ws, task=legacy_custom, device="cpu")
        assert not (tmp_path / bad_ws).exists()

    with pytest.raises(UVMConfigError, match="ModelSpecAwareTaskProtocol"):
        factory.resume("valid_rgb_ws", selector="last", task=legacy_custom, device="cpu")
    with pytest.raises(UVMConfigError, match="ModelSpecAwareTaskProtocol"):
        factory.load_for_evaluation(
            "valid_rgb_ws", selector="last", task=legacy_custom, device="cpu"
        )
    with pytest.raises(UVMConfigError, match="ModelSpecAwareTaskProtocol"):
        factory.record_evaluation(
            "valid_rgb_ws", [valid_batch], selector="last", task=legacy_custom, device="cpu"
        )

    # Vision ModelSpec with task=None MUST NOT fall back to LegacyClassificationTask
    preproc_only_vision = ModelSpec(
        architecture_name="vision_backbone_cls",
        architecture_config={"num_classes": 3},
        output_schema=build_vision_classification_schema(vocab, input_spec=None),
        preprocessing_spec=spec_rgb.to_preprocessing_spec(),
    )
    meta_only_vision = ModelSpec(
        architecture_name="vision_backbone_cls",
        architecture_config={"num_classes": 3},
        output_schema=build_vision_classification_schema(vocab, input_spec=spec_rgb),
        preprocessing_spec=None,
    )
    for idx, marker_spec in enumerate((model_spec_rgb, preproc_only_vision, meta_only_vision)):
        ws_id = f"vision_no_task_{idx}"
        with pytest.raises(UVMConfigError, match="legacy classification fallback is disabled"):
            factory.create(marker_spec, model_id=ws_id, task=None, device="cpu")
        assert not (tmp_path / ws_id).exists()

    with pytest.raises(UVMConfigError, match="legacy classification fallback is disabled"):
        factory.resume("valid_rgb_ws", selector="last", task=None, device="cpu")
    with pytest.raises(UVMConfigError, match="legacy classification fallback is disabled"):
        factory.record_evaluation(
            "valid_rgb_ws", [valid_batch], selector="last", task=None, device="cpu"
        )
    with pytest.raises(UVMConfigError, match="legacy classification fallback is disabled"):
        factory.load_for_evaluation("valid_rgb_ws", selector="last", task=None, device="cpu")

    # Persist checkpoints for both single-marker Vision specs (preprocessing-only & schema-only)
    # and prove load_for_evaluation(..., task=None) fails BEFORE model build or checkpoint load.
    preproc_ws_id = "valid_preproc_only_ws"
    meta_ws_id = "valid_meta_only_ws"
    for ws_id, marker_spec in (
        (preproc_ws_id, preproc_only_vision),
        (meta_ws_id, meta_only_vision),
    ):
        with factory.create(marker_spec, model_id=ws_id, task=ok_task, device="cpu") as m_inst:
            m_inst.train([valid_batch], epochs=1, auto_checkpoint=True)

    build_calls = 0
    snapshot_load_calls = 0
    spy_builders = ModelBuilderRegistry(register_builtins=False)

    def _spy_build(spec: ModelSpec, dev: torch.device | None) -> UVMModule:
        nonlocal build_calls
        build_calls += 1
        return _build(spec, dev)

    spy_builders.register("vision_backbone_cls", _spy_build)
    spy_factory = ModelInstanceFactory(tmp_path, builder_registry=spy_builders)

    import uvm.instances.factory as factory_mod

    orig_load_snapshot = factory_mod.load_generation_snapshot

    def _spy_load_snapshot(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal snapshot_load_calls
        snapshot_load_calls += 1
        return orig_load_snapshot(*args, **kwargs)

    monkeypatch.setattr(factory_mod, "load_generation_snapshot", _spy_load_snapshot)

    for ws_id in (preproc_ws_id, meta_ws_id):
        with pytest.raises(UVMConfigError, match="legacy classification fallback is disabled"):
            spy_factory.load_for_evaluation(ws_id, selector="last", task=None, device="cpu")
    assert build_calls == 0
    assert snapshot_load_calls == 0

    # Channel-count mismatch (identical semantics/layout/range; only num_channels differs)
    ms_4ch = VisionInputSpec(
        channel_semantics=ChannelSemantics.MULTISPECTRAL,
        num_channels=4,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
        expected_height=64,
        expected_width=64,
    )
    ms_5ch = VisionInputSpec(
        channel_semantics=ChannelSemantics.MULTISPECTRAL,
        num_channels=5,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
        expected_height=64,
        expected_width=64,
    )
    ms_4ch_model_spec = ModelSpec(
        architecture_name="vision_backbone_cls",
        architecture_config={"num_classes": 3},
        output_schema=build_vision_classification_schema(vocab, input_spec=ms_4ch),
        preprocessing_spec=ms_4ch.to_preprocessing_spec(),
    )
    ms_5ch_task = _IntegratedVisionClassificationTask(vocabulary=vocab, input_spec=ms_5ch)
    with pytest.raises(UVMConfigError, match="incompatible"):
        factory.create(
            ms_4ch_model_spec, model_id="ms_channel_mismatch", task=ms_5ch_task, device="cpu"
        )
    assert not (tmp_path / "ms_channel_mismatch").exists()

    # Vision ModelSpec missing required input contract rejected when task requires input_spec
    unmarked_cls_spec = ModelSpec(
        architecture_name="vision_backbone_cls",
        architecture_config={"num_classes": 3},
        output_schema=build_vision_classification_schema(vocab, input_spec=None),
        preprocessing_spec=None,
    )
    with pytest.raises(UVMConfigError, match="missing required VisionInputSpec"):
        factory.create(unmarked_cls_spec, model_id="missing_input_decl", task=ok_task, device="cpu")
    assert not (tmp_path / "missing_input_decl").exists()


class _IntegratedVisionDetectionTask:
    """Concrete detection task test double enforcing schema & predicted outputs via IMI-3."""

    task_name: str = VISION_DETECTION_TASK_TYPE

    def __init__(
        self,
        *,
        vocabulary: ClassVocabulary,
        input_spec: VisionInputSpec,
        box_format: BoxFormat = BoxFormat.CXCYWH,
        coordinate_system: CoordinateSystem = CoordinateSystem.NORMALIZED,
        corrupt_mode: str = "none",
    ) -> None:
        self._vocab = vocabulary
        self._input_spec = input_spec
        self._box_format = box_format
        self._coordinate_system = coordinate_system
        self._rng: ScopedRNGContext | None = None
        self.corrupt_mode = corrupt_mode
        self._output_schema = build_vision_detection_schema(
            vocabulary,
            coordinate_system=coordinate_system,
            box_format=box_format,
            input_spec=input_spec,
        )

    @property
    def output_schema(self) -> OutputSchema:
        return self._output_schema

    @property
    def rng_context(self) -> ScopedRNGContext | None:
        return self._rng

    @property
    def input_spec(self) -> VisionInputSpec:
        return self._input_spec

    @property
    def requires_input_spec(self) -> bool:
        return True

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
            raise UVMConfigError("Task vocabulary mismatches OutputSchema vocabulary.")

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        validate_vision_task_model_spec(self, model_spec)

    def validate_input_batch(self, images: VisionImageBatch) -> None:
        self._input_spec.validate_batch(images)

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
            metrics={"box_count": float(batch.targets.total_objects)},
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[VisionDetectionBatch],
        device: torch.device,
    ) -> TaskEvalResult:
        losses: list[float] = []
        with torch.no_grad():
            for raw_batch in dataloader:
                batch = self.move_batch_to_device(raw_batch, device)
                self.validate_input_batch(batch.images)
                out = model(batch.images.tensor)
                score = float(torch.sigmoid(out.mean()).item())
                pred_scores = torch.tensor(
                    [1.25 if self.corrupt_mode == "bad_score" else score],
                    dtype=torch.float32,
                    device=device,
                )
                pred_labels = torch.tensor([0], dtype=torch.int64, device=device)
                if self.corrupt_mode == "oob":
                    pred_boxes = torch.tensor(
                        [[0.85, 0.5, 0.6, 0.4]], dtype=torch.float32, device=device
                    )
                elif self.corrupt_mode == "inverted":
                    pred_boxes = torch.tensor(
                        [[0.5, 0.5, -0.2, 0.3]], dtype=torch.float32, device=device
                    )
                else:
                    pred_boxes = torch.tensor(
                        [[0.5, 0.5, 0.4, 0.4]], dtype=torch.float32, device=device
                    )
                self.validate_predictions(
                    boxes=pred_boxes,
                    scores=pred_scores,
                    labels=pred_labels,
                    image_size=batch.images.spatial_size,
                )
                losses.append(float((out ** 2).mean().item()))
        return TaskEvalResult(
            loss=sum(losses) / max(1, len(losses)),
            primary_metric_name="map_50",
            primary_metric_value=0.5,
            metrics={"map_50": 0.5},
        )


@pytest.mark.integration
def test_vision_detection_contract_enforcement_and_lifecycle(tmp_path: Path) -> None:
    vocab = ClassVocabulary(("box", "circle"))
    input_spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        expected_height=64,
        expected_width=64,
    )
    det_schema = build_vision_detection_schema(
        vocab,
        coordinate_system=CoordinateSystem.NORMALIZED,
        box_format=BoxFormat.CXCYWH,
        input_spec=input_spec,
    )
    model_spec = ModelSpec(
        architecture_name="vision_backbone_det",
        architecture_config={"num_classes": 2},
        output_schema=det_schema,
        preprocessing_spec=input_spec.to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw", learning_rate=1e-2, batch_size=2, epochs=1, seed=9
        ),
    )

    builders = ModelBuilderRegistry(register_builtins=False)

    def _build(_spec: ModelSpec, dev: torch.device | None) -> UVMModule:
        return _BackboneVisionClassifier(num_classes=2, device=dev)

    builders.register("vision_backbone_det", _build)
    factory = ModelInstanceFactory(tmp_path, builder_registry=builders)

    # 1. Task box_format conflict rejected BEFORE workspace creation
    wrong_fmt_task = _IntegratedVisionDetectionTask(
        vocabulary=vocab,
        input_spec=input_spec,
        box_format=BoxFormat.XYXY,
        coordinate_system=CoordinateSystem.NORMALIZED,
    )
    assert isinstance(wrong_fmt_task, VisionDetectionTaskProtocol)
    with pytest.raises(UVMConfigError, match="box_format"):
        factory.create(model_spec, model_id="det_bad_fmt", task=wrong_fmt_task, device="cpu")
    assert not (tmp_path / "det_bad_fmt").exists()

    # 2. Task coordinate_system conflict rejected BEFORE workspace creation
    wrong_coord_task = _IntegratedVisionDetectionTask(
        vocabulary=vocab,
        input_spec=input_spec,
        box_format=BoxFormat.CXCYWH,
        coordinate_system=CoordinateSystem.ABSOLUTE,
    )
    with pytest.raises(UVMConfigError, match="coordinate_system"):
        factory.create(model_spec, model_id="det_bad_coord", task=wrong_coord_task, device="cpu")
    assert not (tmp_path / "det_bad_coord").exists()

    # 3. Valid create -> train -> evaluate(save_record) -> resume -> load_for_evaluation -> record
    det_batch = VisionDetectionBatch(
        images=VisionImageBatch(
            tensor=torch.rand((2, 3, 64, 64)),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        ),
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.empty(image_size=(64, 64)),
                DetectionAnnotation.from_tensors(
                    torch.tensor([[8.0, 12.0, 40.0, 48.0]]),
                    torch.tensor([1]),
                    image_size=(64, 64),
                ),
            ]
        ),
    )
    ok_task = _IntegratedVisionDetectionTask(
        vocabulary=vocab,
        input_spec=input_spec,
        box_format=BoxFormat.CXCYWH,
        coordinate_system=CoordinateSystem.NORMALIZED,
    )
    with factory.create(
        model_spec,
        model_id="det_lifecycle_ws",
        task=ok_task,
        device="cpu",
        best_metric_name="val_loss",
        best_metric_mode="min",
    ) as inst:
        inst.train([det_batch], epochs=1, auto_checkpoint=True)
        eval_res = inst.evaluate([det_batch], save_record=True)
        assert eval_res.primary_metric_name == "map_50"
        assert inst.last_generation_id == 1

        # 4. Corrupt predictions fail cleanly inside ModelInstance.evaluate()
        for bad_mode in ("oob", "inverted", "bad_score"):
            ok_task.corrupt_mode = bad_mode
            with pytest.raises(UVMDataValidationError):
                inst.evaluate([det_batch], save_record=False)
        ok_task.corrupt_mode = "none"

    resumed_task = _IntegratedVisionDetectionTask(vocabulary=vocab, input_spec=input_spec)
    with factory.resume(
        "det_lifecycle_ws", selector="last", task=resumed_task, device="cpu"
    ) as resumed:
        assert resumed.last_generation_id == 1
        assert resumed.current_epoch == 1

    eval_only_task = _IntegratedVisionDetectionTask(vocabulary=vocab, input_spec=input_spec)
    with factory.load_for_evaluation(
        "det_lifecycle_ws", selector="last", task=eval_only_task, device="cpu"
    ) as ro:
        ro_res = ro.evaluate([det_batch], save_record=False)
        assert ro_res.primary_metric_value == 0.5

    # 5. factory.record_evaluation() rejects corrupt predictions without writing a new record
    ws = factory.workspace_registry.get("det_lifecycle_ws")
    before_count = len(list_evaluation_records(ws))
    corrupt_eval_task = _IntegratedVisionDetectionTask(
        vocabulary=vocab, input_spec=input_spec, corrupt_mode="oob"
    )
    with pytest.raises(UVMDataValidationError):
        factory.record_evaluation(
            "det_lifecycle_ws", [det_batch], selector="last", task=corrupt_eval_task, device="cpu"
        )
    assert len(list_evaluation_records(ws)) == before_count

    valid_rec_task = _IntegratedVisionDetectionTask(vocabulary=vocab, input_spec=input_spec)
    rec = factory.record_evaluation(
        "det_lifecycle_ws", [det_batch], selector="last", task=valid_rec_task, device="cpu"
    )
    assert rec.generation_id == 1
    assert len(list_evaluation_records(ws)) == before_count + 1
