"""Unit tests for VisionFCOSDetectionTask, FCOS loss/decode, and detection predictions."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from uvm.architectures import (
    UVMBackboneConfig,
    UVMFCOSDetector,
    UVMFCOSDetectorConfig,
    UVMPANNeckConfig,
)
from uvm.core.contracts import (
    ModelSpecAwareTaskProtocol,
    PredictableTaskProtocol,
    TrainableTaskProtocol,
)
from uvm.core.device import is_cuda_available
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMNumericalError,
)
from uvm.core.module import UVMModule
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import ModelSpec
from uvm.data.vision import VisionCollationConfig, collate_detection_samples
from uvm.ops import generate_grid_points
from uvm.tasks import (
    DetectionPrediction,
    FCOSInferenceConfig,
    FCOSLossConfig,
    VisionDetectionBatch,
    VisionDetectionTaskProtocol,
    VisionFCOSDetectionTask,
    build_vision_detection_schema,
)
from uvm.vision import (
    AdaptedDetectionSample,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    DetectionAnnotation,
    DetectionBatch,
    DetectionEvaluationConfig,
    ImageLayout,
    PixelRangePolicy,
    VisionImage,
    VisionImageBatch,
    VisionInputSpec,
)


def _tiny_detector(
    num_classes: int = 2,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> UVMFCOSDetector:
    cfg = UVMFCOSDetectorConfig(
        backbone=UVMBackboneConfig(
            in_channels=3,
            stem_channels=8,
            stage_channels=(8, 16, 24, 32),
            stage_depths=(1, 1, 1, 1),
            out_indices=(3, 4, 5),
            use_spp=False,
            min_input_size=64,
            max_stride=32,
        ),
        neck=UVMPANNeckConfig(in_channels=(16, 24, 32), out_channels=16),
        num_classes=num_classes,
    )
    return UVMFCOSDetector(cfg, device=device, dtype=dtype)


def _rgb_spec() -> VisionInputSpec:
    return VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


@pytest.mark.unit
def test_fcos_detection_task_ordinary_negative_only_and_ignored_targets() -> None:
    vocab = ClassVocabulary(("helmet", "vest"))
    spec = _rgb_spec()
    task = VisionFCOSDetectionTask(vocabulary=vocab, input_spec=spec)
    assert isinstance(task, TrainableTaskProtocol)
    assert isinstance(task, ModelSpecAwareTaskProtocol)
    assert isinstance(task, VisionDetectionTaskProtocol)
    assert isinstance(task, PredictableTaskProtocol)

    model = _tiny_detector(num_classes=2)
    model_spec = ModelSpec(
        architecture_name="uvm_fcos_detector",
        architecture_config=model.architecture_config(),
        output_schema=build_vision_detection_schema(vocab, input_spec=spec),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    task.validate_model_spec(model_spec)

    # 1. Mixed batch: 1 ordinary box + 1 negative image.
    mixed_batch = VisionDetectionBatch(
        images=VisionImageBatch(
            tensor=torch.rand((2, 3, 64, 64)),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        ),
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.from_tensors(
                    torch.tensor([[8.0, 8.0, 48.0, 48.0]], dtype=torch.float32),
                    torch.tensor([0], dtype=torch.int64),
                    image_size=(64, 64),
                ),
                DetectionAnnotation.empty(image_size=(64, 64)),
            ]
        ),
    )
    model.train()
    res_mixed = task.train_step(model, mixed_batch)
    assert res_mixed.primary_metric is None
    assert res_mixed.metrics["pos_count"] > 0.0
    res_mixed.loss.backward()  # type: ignore[no-untyped-call]
    for param in model.parameters():
        assert param.grad is not None and torch.all(torch.isfinite(param.grad))

    model.zero_grad()

    # 2. Negative-only batch (0 positives): finite zero reg/ctr losses & valid backward grads.
    neg_only_batch = VisionDetectionBatch(
        images=VisionImageBatch(
            tensor=torch.rand((2, 3, 64, 64)),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        ),
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.empty(image_size=(64, 64)),
                DetectionAnnotation.empty(image_size=(64, 64)),
            ]
        ),
    )
    res_neg = task.train_step(model, neg_only_batch)
    assert res_neg.metrics["pos_count"] == 0.0
    assert res_neg.metrics["loss_reg"] == 0.0
    assert res_neg.metrics["loss_ctr"] == 0.0
    res_neg.loss.backward()  # type: ignore[no-untyped-call]
    for param in model.parameters():
        assert param.grad is not None and torch.all(torch.isfinite(param.grad))

    model.zero_grad()

    # 3. Difficult + crowd ignored metadata in VisionDetectionBatch -> zero positives masked.
    ign_batch = VisionDetectionBatch(
        images=VisionImageBatch(
            tensor=torch.rand((1, 3, 64, 64)),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        ),
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.from_tensors(
                    torch.tensor([[8.0, 8.0, 48.0, 48.0], [10.0, 10.0, 40.0, 40.0]]),
                    torch.tensor([0, 1]),
                    image_size=(64, 64),
                    metadata={
                        "is_difficult": [True, False],
                        "is_crowd": [False, True],
                    },
                )
            ]
        ),
    )
    res_ign = task.train_step(model, ign_batch)
    assert res_ign.metrics["pos_count"] == 0.0

    # 4. Malformed metadata and difficult+crowd mutual exclusion fail loudly.
    bad_bool_batch = VisionDetectionBatch(
        images=ign_batch.images,
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.from_tensors(
                    torch.tensor([[8.0, 8.0, 48.0, 48.0]]),
                    torch.tensor([0]),
                    image_size=(64, 64),
                    metadata={"is_difficult": [1]},
                )
            ]
        ),
    )
    with pytest.raises(UVMDataValidationError, match="must be bool"):
        task.train_step(model, bad_bool_batch)

    both_flags_batch = VisionDetectionBatch(
        images=ign_batch.images,
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.from_tensors(
                    torch.tensor([[8.0, 8.0, 48.0, 48.0]]),
                    torch.tensor([0]),
                    image_size=(64, 64),
                    metadata={"is_difficult": [True], "is_crowd": [True]},
                )
            ]
        ),
    )
    with pytest.raises(UVMDataValidationError, match="both difficult and crowd"):
        task.train_step(model, both_flags_batch)

    # 5. CollatedDetectionBatch precomputed flags also preserve difficult/crowd semantics.
    collated_ign = collate_detection_samples(
        [
            AdaptedDetectionSample(
                image=VisionImage(
                    tensor=torch.rand((3, 64, 64)),
                    channel_semantics=ChannelSemantics.RGB,
                    range_policy=PixelRangePolicy.FLOAT_0_1,
                ),
                annotation=ign_batch.targets.annotations[0],
            )
        ],
        config=VisionCollationConfig(pad_to_max=False),
    )
    res_collated_ign = task.train_step(model, collated_ign)
    assert res_collated_ign.metrics["pos_count"] == 0.0
    eval_ign_direct = task.evaluate(model, [ign_batch], torch.device("cpu"))
    eval_ign_collated = task.evaluate(model, [collated_ign], torch.device("cpu"))
    assert eval_ign_direct.metrics["map"] == 0.0
    assert eval_ign_collated.metrics["map"] == 0.0


@pytest.mark.unit
def test_fcos_padded_region_masking_excludes_border_from_loss_gradients() -> None:
    """Points outside valid_regions must have zero focal loss gradient contribution."""

    @dataclass(frozen=True)
    class _DirectRawOutput:
        cls_logits: torch.Tensor
        reg_preds: torch.Tensor
        ctr_logits: torch.Tensor
        feature_shapes: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
        strides: tuple[int, int, int]

    class _PassthroughModel(UVMModule):
        def __init__(self, cls_param: torch.Tensor) -> None:
            super().__init__()
            self._cls_logits = cls_param

        def forward(self, x: torch.Tensor) -> _DirectRawOutput:
            n = x.shape[0]
            h, w = x.shape[2], x.shape[3]
            shapes = ((h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32))
            total_pts = sum(sh * sw for sh, sw in shapes)
            assert self._cls_logits.shape == (n, total_pts, 1)
            return _DirectRawOutput(
                cls_logits=self._cls_logits,
                reg_preds=torch.ones((n, total_pts, 4), dtype=x.dtype, device=x.device),
                ctr_logits=torch.zeros((n, total_pts), dtype=x.dtype, device=x.device),
                feature_shapes=shapes,
                strides=(8, 16, 32),
            )

    # Sample 1 is 32x32 inside a 64x64 padded canvas -> valid_region = (0, 0, 32, 32).
    samples = [
        AdaptedDetectionSample(
            image=VisionImage(
                tensor=torch.rand((3, 32, 32)),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            ),
            annotation=DetectionAnnotation.empty(image_size=(32, 32)),
        ),
        AdaptedDetectionSample(
            image=VisionImage(
                tensor=torch.rand((3, 64, 64)),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            ),
            annotation=DetectionAnnotation.from_tensors(
                torch.tensor([[8.0, 8.0, 48.0, 48.0]]),
                torch.tensor([0]),
                image_size=(64, 64),
            ),
        ),
    ]
    collated = collate_detection_samples(
        samples,
        config=VisionCollationConfig(pad_to_max=True, pad_to_divisible=32),
    )
    assert collated.valid_regions[0] == (0, 0, 32, 32)

    shapes = ((8, 8), (4, 4), (2, 2))
    total_pts = 84
    cls_logits = torch.zeros((2, total_pts, 1), dtype=torch.float32, requires_grad=True)
    model = _PassthroughModel(cls_logits)
    task = VisionFCOSDetectionTask(vocabulary=ClassVocabulary(("box",)), input_spec=_rgb_spec())
    step_res = task.train_step(model, collated)
    step_res.loss.backward()  # type: ignore[no-untyped-call]
    assert cls_logits.grad is not None

    pts, _ = generate_grid_points(shapes, (8, 16, 32))
    in_valid_0 = (pts[:, 0] < 32.0) & (pts[:, 1] < 32.0)
    # Padded border points on sample 0 must receive strictly zero gradient.
    assert torch.all(cls_logits.grad[0, ~in_valid_0] == 0.0)
    assert torch.any(cls_logits.grad[0, in_valid_0] != 0.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("box_format", "coord_system"),
    [
        (BoxFormat.XYXY, CoordinateSystem.ABSOLUTE),
        (BoxFormat.CXCYWH, CoordinateSystem.NORMALIZED),
        (BoxFormat.XYWH, CoordinateSystem.ABSOLUTE),
    ],
)
def test_fcos_decode_clipping_degenerate_drop_nms_and_schema_contracts(
    box_format: BoxFormat,
    coord_system: CoordinateSystem,
) -> None:
    """Verify decode -> valid-region clip -> degenerate drop -> NMS -> schema validation."""

    @dataclass(frozen=True)
    class _FixedRawOutput:
        cls_logits: torch.Tensor
        reg_preds: torch.Tensor
        ctr_logits: torch.Tensor
        feature_shapes: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
        strides: tuple[int, int, int]

    class _FixedDetector(UVMModule):
        def forward(self, x: torch.Tensor) -> _FixedRawOutput:
            n = x.shape[0]
            shapes = ((8, 8), (4, 4), (2, 2))
            total_pts = 84
            cls_l = torch.full((n, total_pts, 2), -10.0, dtype=x.dtype, device=x.device)
            reg_p = torch.full((n, total_pts, 4), 2.0, dtype=x.dtype, device=x.device)
            ctr_l = torch.full((n, total_pts), 4.0, dtype=x.dtype, device=x.device)

            # Point 0 center (4.0, 4.0): valid box inside (0,0,32,32) after clip -> [0,0,14,14].
            cls_l[:, 0, 0] = 5.0
            reg_p[:, 0] = torch.tensor([10.0, 10.0, 10.0, 10.0], dtype=x.dtype, device=x.device)
            # Point 7 (59.5, 4.0): wholly in padded border x in [49.5, 69.5].
            # Clipping to valid_region (0, 0, 32, 32) yields width 0 -> must be dropped.
            cls_l[:, 7, 1] = 5.0
            reg_p[:, 7] = torch.tensor([10.0, 2.0, 10.0, 2.0], dtype=x.dtype, device=x.device)

            return _FixedRawOutput(
                cls_logits=cls_l,
                reg_preds=reg_p,
                ctr_logits=ctr_l,
                feature_shapes=shapes,
                strides=(8, 16, 32),
            )

    vocab = ClassVocabulary(("helmet", "vest"))
    task = VisionFCOSDetectionTask(
        vocabulary=vocab,
        input_spec=_rgb_spec(),
        box_format=box_format,
        coordinate_system=coord_system,
        inference_config=FCOSInferenceConfig(score_threshold=0.5, iou_threshold=0.5),
    )
    model = _FixedDetector()
    model.train()
    imgs = VisionImageBatch(
        tensor=torch.rand((1, 3, 64, 64)),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    preds = task.predict(model, imgs, valid_regions=[(0, 0, 32, 32)])
    assert model.training is True
    assert isinstance(preds, DetectionPrediction)
    assert preds.batch_size == 1
    assert preds[0].num_detections == 1
    assert preds[0].predicted_names == ("helmet",)
    assert isinstance(preds[0].to_annotation(), DetectionAnnotation)

    formatted = preds.to_formatted_tensors(task.output_schema)
    assert len(formatted) == 1
    f_boxes, f_scores, f_labels = formatted[0]
    task.validate_predictions(
        boxes=f_boxes,
        scores=f_scores,
        labels=f_labels,
        image_size=(64, 64),
        tolerance=1e-4,
    )

    # Single-image inference also works seamlessly.
    single_img = VisionImage(
        tensor=torch.rand((3, 64, 64)),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    single_pred = task.predict(model, single_img)
    assert single_pred.batch_size == 2 or single_pred.batch_size == 1
    assert single_pred[0].num_detections == 2


@pytest.mark.unit
def test_fcos_detection_task_invalid_outputs_and_evaluate_presets() -> None:
    vocab = ClassVocabulary(("cat", "dog"))
    spec = _rgb_spec()
    model = _tiny_detector(num_classes=2)

    # Corrupt model outputs rejected loudly and training mode preserved.
    @dataclass(frozen=True)
    class _Raw:
        cls_logits: torch.Tensor
        reg_preds: torch.Tensor
        ctr_logits: torch.Tensor
        feature_shapes: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
        strides: tuple[int, int, int]

    class _BadDetector(UVMModule):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def forward(self, x: torch.Tensor) -> _Raw:
            n = x.shape[0]
            reg = torch.ones((n, 84, 4), dtype=x.dtype, device=x.device)
            if self.mode == "neg_reg":
                reg[0, 0, 0] = -0.1
            cls_l = torch.zeros((n, 84, 2), dtype=x.dtype, device=x.device)
            if self.mode == "nan":
                cls_l[0, 0, 0] = float("nan")
            return _Raw(
                cls_logits=cls_l,
                reg_preds=reg,
                ctr_logits=torch.zeros((n, 84), dtype=x.dtype, device=x.device),
                feature_shapes=((8, 8), (4, 4), (2, 2)),
                strides=(8, 16, 32),
            )

    task = VisionFCOSDetectionTask(vocabulary=vocab, input_spec=spec)
    imgs = VisionImageBatch(
        tensor=torch.rand((1, 3, 64, 64)),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    for mode, exc_cls in (("neg_reg", UVMDataValidationError), ("nan", UVMNumericalError)):
        bad_m = _BadDetector(mode)
        bad_m.train()
        with pytest.raises(exc_cls):
            task.predict(bad_m, imgs)
        assert bad_m.training is True

    # Invalid configs rejected cleanly.
    with pytest.raises(UVMConfigError):
        FCOSLossConfig(focal_alpha=1.5)
    with pytest.raises(UVMConfigError):
        FCOSInferenceConfig(iou_threshold=1.5)

    # Evaluate defaults to coco_style & 'map', and supports voc preset cleanly.
    batch = VisionDetectionBatch(
        images=imgs,
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.from_tensors(
                    torch.tensor([[8.0, 8.0, 48.0, 48.0]]),
                    torch.tensor([0]),
                    image_size=(64, 64),
                )
            ]
        ),
    )
    eval_coco = task.evaluate(model, [batch], torch.device("cpu"))
    assert eval_coco.primary_metric_name == "map"
    assert "map_50" in eval_coco.metrics
    assert "mean_iou" in eval_coco.metrics

    voc_task = VisionFCOSDetectionTask(
        vocabulary=vocab,
        input_spec=spec,
        evaluation_config=DetectionEvaluationConfig.voc(),
    )
    eval_voc = voc_task.evaluate(model, [batch], torch.device("cpu"))
    assert eval_voc.primary_metric_name == "map"
    assert "map_50" in eval_voc.metrics

    with pytest.raises(UVMDataValidationError, match="0 samples"):
        task.evaluate(model, [], torch.device("cpu"))


@pytest.mark.unit
@pytest.mark.cuda
def test_fcos_detection_task_cuda_execution() -> None:
    if not is_cuda_available():
        pytest.skip("CUDA device unavailable on host")
    vocab = ClassVocabulary(("box",))
    spec = _rgb_spec()
    task = VisionFCOSDetectionTask(vocabulary=vocab, input_spec=spec)
    model = _tiny_detector(num_classes=1, device="cuda")

    cpu_imgs = VisionImageBatch(
        tensor=torch.rand((1, 3, 64, 64), device="cpu"),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    with pytest.raises(UVMDeviceError):
        task.predict(model, cpu_imgs)

    cuda_batch = VisionDetectionBatch(
        images=cpu_imgs.to("cuda"),
        targets=DetectionBatch.from_annotations(
            [
                DetectionAnnotation.from_tensors(
                    torch.tensor([[8.0, 8.0, 48.0, 48.0]], device="cuda"),
                    torch.tensor([0], device="cuda"),
                    image_size=(64, 64),
                )
            ]
        ),
    )
    step_res = task.train_step(model, cuda_batch)
    assert step_res.loss.device.type == "cuda"
    pred = task.predict(model, cuda_batch.images)
    assert pred[0].device.type == "cuda"
