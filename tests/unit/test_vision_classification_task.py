"""Unit tests for VisionClassificationTask and ClassificationPrediction."""

from __future__ import annotations

import pytest
import torch

from uvm.architectures import UVMBackboneConfig, UVMClassifier, UVMClassifierConfig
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
    UVMShapeError,
)
from uvm.core.module import UVMModule
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import ModelSpec
from uvm.data.vision import VisionCollationConfig, collate_classification_samples
from uvm.tasks import (
    ClassificationPrediction,
    VisionClassificationBatch,
    VisionClassificationTask,
    VisionClassificationTaskProtocol,
    build_vision_classification_schema,
)
from uvm.vision import (
    AdaptedClassificationSample,
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionImage,
    VisionImageBatch,
    VisionInputSpec,
)


def _tiny_classifier(
    num_classes: int = 3,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> UVMClassifier:
    cfg = UVMClassifierConfig(
        backbone=UVMBackboneConfig(
            in_channels=3,
            stem_channels=8,
            stage_channels=(8, 16, 24, 32),
            stage_depths=(1, 1, 1, 1),
            out_indices=(5,),
            use_spp=False,
            min_input_size=64,
            max_stride=32,
        ),
        num_classes=num_classes,
    )
    return UVMClassifier(cfg, device=device, dtype=dtype)


def _rgb_spec() -> VisionInputSpec:
    return VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


@pytest.mark.unit
def test_classification_task_contracts_train_eval_and_single_batch_predict() -> None:
    vocab = ClassVocabulary(("cat", "dog", "bird"))
    spec = _rgb_spec()
    task = VisionClassificationTask(vocabulary=vocab, input_spec=spec)
    assert isinstance(task, TrainableTaskProtocol)
    assert isinstance(task, ModelSpecAwareTaskProtocol)
    assert isinstance(task, VisionClassificationTaskProtocol)
    assert isinstance(task, PredictableTaskProtocol)

    model = _tiny_classifier(num_classes=3)
    model_spec = ModelSpec(
        architecture_name="uvm_classifier",
        architecture_config=model.architecture_config(),
        output_schema=build_vision_classification_schema(vocab, input_spec=spec),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    task.validate_model_spec(model_spec)

    bad_nc_spec = ModelSpec(
        architecture_name="uvm_classifier",
        architecture_config={**model.architecture_config(), "num_classes": 5},
        output_schema=build_vision_classification_schema(vocab, input_spec=spec),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="num_classes"):
        task.validate_model_spec(bad_nc_spec)

    # Train step on VisionClassificationBatch & backward finite check.
    raw_batch = VisionClassificationBatch(
        images=VisionImageBatch(
            tensor=torch.rand((2, 3, 64, 64), dtype=torch.float32),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        ),
        labels=torch.tensor([0, 2], dtype=torch.int64),
        num_classes=3,
    )
    model.train()
    step_res = task.train_step(model, raw_batch)
    assert step_res.batch_size == 2
    assert step_res.loss_reduction == "mean"
    assert step_res.primary_metric is not None
    step_res.loss.backward()  # type: ignore[no-untyped-call]
    for param in model.parameters():
        assert param.grad is not None and torch.all(torch.isfinite(param.grad))

    # Train step on CollatedClassificationBatch (padded).
    samples = [
        AdaptedClassificationSample(
            image=VisionImage(
                tensor=torch.rand((3, 48, 40)),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            ),
            label=1,
        ),
        AdaptedClassificationSample(
            image=VisionImage(
                tensor=torch.rand((3, 64, 64)),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            ),
            label=2,
        ),
    ]
    collated = collate_classification_samples(
        samples,
        config=VisionCollationConfig(pad_to_max=True, pad_to_divisible=32),
    )
    collated_res = task.train_step(model, collated)
    assert collated_res.batch_size == 2

    # Single-image and batch prediction preserve model.training mode.
    single_img = VisionImage(
        tensor=torch.rand((3, 64, 64)),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    assert model.training is True
    single_pred = task.predict(model, single_img)
    assert model.training is True
    assert isinstance(single_pred, ClassificationPrediction)
    assert single_pred.batch_size == 1
    assert len(single_pred.predicted_names) == 1
    assert single_pred.predicted_names[0] in vocab.classes
    assert torch.allclose(single_pred.probabilities.sum(dim=-1), torch.ones(1))

    batch_pred = task.predict(model, raw_batch.images)
    assert batch_pred.batch_size == 2
    assert batch_pred.top1_scores.shape == (2,)

    # Evaluation computes ClassificationMetrics and restores training mode.
    model.train()
    eval_res = task.evaluate(model, [raw_batch, collated], torch.device("cpu"))
    assert model.training is True
    assert eval_res.primary_metric_name == "accuracy"
    assert 0.0 <= eval_res.primary_metric_value <= 1.0
    assert "macro_f1" in eval_res.metrics

    with pytest.raises(UVMDataValidationError, match="0 samples"):
        task.evaluate(model, [], torch.device("cpu"))


@pytest.mark.unit
def test_classification_task_invalid_inputs_outputs_and_training_mode_restore() -> None:
    vocab = ClassVocabulary(("a", "b"))
    spec = _rgb_spec()
    task = VisionClassificationTask(vocabulary=vocab, input_spec=spec)
    model = _tiny_classifier(num_classes=2)

    # Wrong channel count / range policy rejected by validate_input_batch.
    bad_imgs = VisionImageBatch(
        tensor=torch.rand((2, 1, 64, 64)),
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    with pytest.raises((UVMConfigError, UVMShapeError)):
        task.predict(model, bad_imgs)

    # Dtype mismatch against model parameters rejected before forward.
    fp64_imgs = VisionImageBatch(
        tensor=torch.rand((2, 3, 64, 64), dtype=torch.float64),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    with pytest.raises(UVMConfigError, match="dtype"):
        task.predict(model, fp64_imgs)

    # Non-finite / wrong-shape outputs rejected loudly and model.training restored on error.
    class _BadLogitsModel(UVMModule):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.mode == "nan":
                out = torch.zeros((x.shape[0], 2), dtype=x.dtype, device=x.device)
                out[0, 0] = float("nan")
                return out
            return torch.zeros((x.shape[0], 5), dtype=x.dtype, device=x.device)

    valid_imgs = VisionImageBatch(
        tensor=torch.rand((2, 3, 64, 64)),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    nan_model = _BadLogitsModel("nan")
    nan_model.train()
    with pytest.raises(UVMNumericalError):
        task.predict(nan_model, valid_imgs)
    assert nan_model.training is True

    bad_shape_model = _BadLogitsModel("shape")
    bad_shape_model.train()
    with pytest.raises(UVMShapeError):
        task.predict(bad_shape_model, valid_imgs)
    assert bad_shape_model.training is True


@pytest.mark.unit
@pytest.mark.cuda
def test_classification_task_cuda_execution_and_device_mismatch() -> None:
    if not is_cuda_available():
        pytest.skip("CUDA device unavailable on host")
    vocab = ClassVocabulary(("a", "b", "c"))
    spec = _rgb_spec()
    task = VisionClassificationTask(vocabulary=vocab, input_spec=spec)
    model = _tiny_classifier(num_classes=3, device="cuda")

    cpu_imgs = VisionImageBatch(
        tensor=torch.rand((2, 3, 64, 64), device="cpu"),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    with pytest.raises(UVMDeviceError):
        task.predict(model, cpu_imgs)

    cuda_batch = VisionClassificationBatch(
        images=cpu_imgs.to("cuda"),
        labels=torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
        num_classes=3,
    )
    pred = task.predict(model, cuda_batch.images)
    assert pred.device.type == "cuda"
    eval_res = task.evaluate(model, [cuda_batch], torch.device("cuda"))
    assert eval_res.primary_metric_name == "accuracy"
