"""Unit and device portability tests for foundational vision input representations."""

from __future__ import annotations

import pytest
import torch

from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.specs import PreprocessingSpec
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionImage,
    VisionImageBatch,
    VisionInputSpec,
)
from uvm.vision.inputs import _denormalization_tolerance


@pytest.mark.unit
@pytest.mark.parametrize(
    ("semantics", "channels"),
    [
        (ChannelSemantics.GRAYSCALE, 1),
        (ChannelSemantics.RGB, 3),
        (ChannelSemantics.BGR, 3),
        (ChannelSemantics.RGBA, 4),
        (ChannelSemantics.MULTISPECTRAL, 6),
    ],
)
def test_valid_channel_semantics_and_batch_unbatch_roundtrip(
    semantics: ChannelSemantics,
    channels: int,
) -> None:
    t = torch.rand((2, channels, 16, 20), dtype=torch.float32)
    batch = VisionImageBatch(
        tensor=t,
        channel_semantics=semantics,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        metadata={"source": "synthetic"},
    )
    assert batch.layout == ImageLayout.NCHW
    assert batch.shape == (2, channels, 16, 20)
    assert batch.batch_size == 2
    assert batch.channels == channels
    assert batch.spatial_size == (16, 20)
    assert len(batch) == 2

    img0 = batch.get_image(0)
    assert isinstance(img0, VisionImage)
    assert img0.layout == ImageLayout.CHW
    assert img0.shape == (channels, 16, 20)
    assert torch.equal(img0.tensor, t[0])

    recollated = VisionImageBatch.from_images(batch.unbind_images())
    assert torch.equal(recollated.tensor, batch.tensor)
    assert recollated.channel_semantics == semantics

    single_batch = img0.to_batch()
    assert single_batch.shape == (1, channels, 16, 20)
    assert torch.equal(single_batch.tensor[0], img0.tensor)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dtype", "policy", "tensor_fn"),
    [
        (
            torch.uint8,
            PixelRangePolicy.UINT8_0_255,
            lambda: torch.randint(0, 256, (1, 3, 8, 8), dtype=torch.uint8),
        ),
        (
            torch.float32,
            PixelRangePolicy.FLOAT_0_1,
            lambda: torch.rand((1, 3, 8, 8), dtype=torch.float32),
        ),
        (
            torch.float64,
            PixelRangePolicy.FLOAT_0_1,
            lambda: torch.rand((1, 3, 8, 8), dtype=torch.float64),
        ),
        (
            torch.float16,
            PixelRangePolicy.FLOAT_0_1,
            lambda: torch.rand((1, 3, 8, 8), dtype=torch.float16),
        ),
        (
            torch.bfloat16,
            PixelRangePolicy.FLOAT_0_1,
            lambda: torch.rand((1, 3, 8, 8), dtype=torch.bfloat16),
        ),
        (
            torch.float32,
            PixelRangePolicy.FLOAT_MINUS_1_1,
            lambda: torch.rand((1, 3, 8, 8), dtype=torch.float32) * 2.0 - 1.0,
        ),
        (
            torch.float32,
            PixelRangePolicy.FLOAT_0_255,
            lambda: torch.rand((1, 3, 8, 8), dtype=torch.float32) * 255.0,
        ),
    ],
)
def test_supported_dtypes_and_range_policies(
    dtype: torch.dtype,
    policy: PixelRangePolicy,
    tensor_fn: object,
) -> None:
    assert callable(tensor_fn)
    t = tensor_fn()
    batch = VisionImageBatch(
        tensor=t,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=policy,
    )
    assert batch.dtype == dtype
    assert batch.range_policy == policy


@pytest.mark.unit
def test_invalid_shapes_layouts_channels_and_dtypes_fail_loudly() -> None:
    # Unbatched passed to batch -> UVMShapeError
    with pytest.raises(UVMShapeError):
        VisionImageBatch(
            tensor=torch.rand(3, 16, 16),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    # Batched passed to unbatched -> UVMShapeError
    with pytest.raises(UVMShapeError):
        VisionImage(
            tensor=torch.rand(1, 3, 16, 16),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    # Explicit unknown layout rejected; unbatched layout on batch rejected;
    # NHWC tensor declared as NCHW fails channel validation without silent permute
    with pytest.raises(UVMConfigError):
        VisionImageBatch(
            tensor=torch.rand(1, 16, 16, 3),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout="INVALID_LAYOUT",  # type: ignore[arg-type]
        )
    with pytest.raises(UVMShapeError):
        VisionImageBatch(
            tensor=torch.rand(1, 16, 16, 3),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout=ImageLayout.NCHW,
        )
    with pytest.raises(UVMShapeError):
        VisionImageBatch(
            tensor=torch.rand(1, 3, 16, 16),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout=ImageLayout.CHW,
        )
    # Zero batch or zero spatial dims rejected
    for bad_shape in ((0, 3, 8, 8), (1, 3, 0, 8), (1, 3, 8, 0)):
        with pytest.raises(UVMShapeError):
            VisionImageBatch(
                tensor=torch.zeros(bad_shape, dtype=torch.float32),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            )
    # Channel semantic mismatches
    with pytest.raises(UVMShapeError):
        VisionImageBatch(
            tensor=torch.zeros(1, 1, 8, 8),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    with pytest.raises(UVMShapeError):
        VisionImageBatch(
            tensor=torch.zeros(1, 3, 8, 8),
            channel_semantics=ChannelSemantics.GRAYSCALE,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    with pytest.raises(UVMShapeError):
        VisionImageBatch(
            tensor=torch.zeros(1, 3, 8, 8),
            channel_semantics=ChannelSemantics.RGBA,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    # Unsupported dtypes
    for bad_dtype in (torch.bool, torch.int32, torch.int64, torch.complex64):
        with pytest.raises(UVMDataValidationError):
            VisionImageBatch(
                tensor=torch.zeros((1, 3, 8, 8), dtype=bad_dtype),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            )
    # Policy vs dtype mismatches
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch(
            tensor=torch.zeros((1, 3, 8, 8), dtype=torch.float32),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.UINT8_0_255,
        )
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch(
            tensor=torch.zeros((1, 3, 8, 8), dtype=torch.uint8),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    # Meta tensor rejected
    with pytest.raises(UVMShapeError):
        VisionImageBatch(
            tensor=torch.empty((1, 3, 8, 8), device="meta", dtype=torch.float32),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )


@pytest.mark.unit
def test_pixel_range_bounds_and_non_finite_validation() -> None:
    # NaN and +/-Inf fail loudly with UVMNumericalError
    nan_t = torch.full((1, 3, 4, 4), float("nan"), dtype=torch.float32)
    with pytest.raises(UVMNumericalError):
        VisionImageBatch(
            tensor=nan_t,
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    inf_t = torch.full((1, 3, 4, 4), float("inf"), dtype=torch.float32)
    with pytest.raises(UVMNumericalError):
        VisionImageBatch(
            tensor=inf_t,
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )

    # Out-of-range checks per explicit policy
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch(
            tensor=torch.full((1, 3, 4, 4), -0.001, dtype=torch.float32),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch(
            tensor=torch.full((1, 3, 4, 4), 1.001, dtype=torch.float32),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
        )
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch(
            tensor=torch.full((1, 3, 4, 4), -1.01, dtype=torch.float32),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_MINUS_1_1,
        )
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch(
            tensor=torch.full((1, 3, 4, 4), 255.1, dtype=torch.float32),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_255,
        )


@pytest.mark.unit
def test_normalization_metadata_conversions_and_autograd_preservation() -> None:
    norm = ImageNormalization(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    payload = norm.to_dict()
    restored_norm = ImageNormalization.from_dict(payload)
    assert restored_norm == norm

    with pytest.raises(UVMConfigError):
        ImageNormalization(mean=(0.5,), std=(0.0,))
    with pytest.raises(UVMConfigError):
        ImageNormalization(mean=(0.5,), std=(-0.1,))
    with pytest.raises(UVMConfigError):
        ImageNormalization(mean=(0.5, 0.5), std=(0.2,))
    with pytest.raises(UVMConfigError):
        ImageNormalization(mean=(float("nan"),), std=(0.5,))
    with pytest.raises(UVMConfigError):
        ImageNormalization(
            mean=(0.5,), std=(0.5,), source_range=PixelRangePolicy.UINT8_0_255
        )
    with pytest.raises(UVMShapeError):
        norm.validate_channels(1)

    # Normalizing UINT8 directly without explicit rescaling is rejected
    u8_batch = VisionImageBatch(
        tensor=torch.tensor([[[[0, 255]], [[128, 64]], [[255, 0]]]], dtype=torch.uint8),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.UINT8_0_255,
    )
    with pytest.raises(UVMConfigError):
        u8_batch.normalize(norm)

    f01_batch = u8_batch.to_float_0_1(dtype=torch.float32)
    assert f01_batch.range_policy == PixelRangePolicy.FLOAT_0_1
    assert torch.allclose(f01_batch.tensor[0, 0, 0], torch.tensor([0.0, 1.0]))

    # Preserves autograd graph on float tensor
    grad_src = torch.tensor([[[[0.0, 1.0]], [[0.5, 0.25]], [[1.0, 0.0]]]], requires_grad=True)
    grad_batch = VisionImageBatch(
        tensor=grad_src,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    normalized = grad_batch.normalize(norm)
    assert normalized.range_policy == PixelRangePolicy.NORMALIZED_FLOAT
    assert normalized.normalization == norm
    assert normalized.tensor.requires_grad

    # Denormalizing handles IEEE-754 boundary rounding cleanly & preserves gradients
    denorm = normalized.denormalize()
    assert denorm.range_policy == PixelRangePolicy.FLOAT_0_1
    assert denorm.normalization is None
    assert torch.allclose(denorm.tensor, grad_src, atol=1e-6)
    denorm.tensor.sum().backward()
    assert grad_src.grad is not None and torch.all(torch.isfinite(grad_src.grad))

    # Missing normalization on NORMALIZED_FLOAT -> error; attached to FLOAT_0_1 -> error
    with pytest.raises(UVMConfigError):
        VisionImageBatch(
            tensor=torch.zeros(1, 3, 4, 4),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
            normalization=None,
        )
    with pytest.raises(UVMConfigError):
        VisionImageBatch(
            tensor=torch.zeros(1, 3, 4, 4),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            normalization=norm,
        )


@pytest.mark.unit
def test_vision_input_spec_and_preprocessing_spec_roundtrip() -> None:
    norm = ImageNormalization(mean=(0.5,), std=(0.25,))
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.GRAYSCALE,
        num_channels=1,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=norm,
        expected_height=32,
        expected_width=64,
        size_divisibility=16,
    )
    preproc: PreprocessingSpec = spec.to_preprocessing_spec(version=1)
    assert preproc.name == "uvm_vision_input"
    assert preproc.version == 1
    assert preproc.steps == ()
    restored = VisionInputSpec.from_preprocessing_spec(preproc)
    assert restored == spec

    # Unsupported PreprocessingSpec version, non-empty steps, wrong name, bad params fail loudly
    with pytest.raises(UVMConfigError, match="version"):
        spec.to_preprocessing_spec(version=2)
    bad_ver_preproc = PreprocessingSpec(name="uvm_vision_input", version=2, params=spec.to_dict())
    with pytest.raises(UVMConfigError, match="version 2"):
        VisionInputSpec.from_preprocessing_spec(bad_ver_preproc)

    bad_steps_preproc = PreprocessingSpec(
        name="uvm_vision_input",
        version=1,
        params=spec.to_dict(),
        steps=({"op": "resize", "height": 64, "width": 64},),
    )
    with pytest.raises(UVMConfigError, match="steps"):
        VisionInputSpec.from_preprocessing_spec(bad_steps_preproc)

    bad_name_preproc = PreprocessingSpec(name="other_pipeline", version=1, params=spec.to_dict())
    with pytest.raises(UVMConfigError, match="other_pipeline"):
        VisionInputSpec.from_preprocessing_spec(bad_name_preproc)

    bad_params_preproc = PreprocessingSpec(
        name="uvm_vision_input",
        version=1,
        params={**spec.to_dict(), "unknown_flag": True},
    )
    with pytest.raises(UVMConfigError, match="unknown_flag"):
        VisionInputSpec.from_preprocessing_spec(bad_params_preproc)

    # Reject non-int version types (including values equal to 1) in both directions
    for bad_ver in (True, False, 1.0, "1"):
        with pytest.raises(UVMConfigError, match="exact int"):
            spec.to_preprocessing_spec(version=bad_ver)  # type: ignore[arg-type]
        mutated_ver = PreprocessingSpec(
            name="uvm_vision_input", version=1, params=spec.to_dict()
        )
        object.__setattr__(mutated_ver, "version", bad_ver)
        object.__setattr__(mutated_ver, "spec_hash", mutated_ver.compute_hash())
        with pytest.raises(UVMConfigError, match="exact int"):
            VisionInputSpec.from_preprocessing_spec(mutated_ver)

    # Reject tampered spec_hash, non-PreprocessingSpec inputs, and missing required params
    tampered_hash = PreprocessingSpec(name="uvm_vision_input", version=1, params=spec.to_dict())
    object.__setattr__(tampered_hash, "spec_hash", "0" * 64)
    with pytest.raises(UVMConfigError, match="hash integrity"):
        VisionInputSpec.from_preprocessing_spec(tampered_hash)

    for bad_obj in (spec.to_dict(), None, "uvm_vision_input"):
        with pytest.raises(UVMConfigError, match="Expected PreprocessingSpec"):
            VisionInputSpec.from_preprocessing_spec(bad_obj)  # type: ignore[arg-type]

    missing_req = PreprocessingSpec(name="uvm_vision_input", version=1, params={})
    with pytest.raises(UVMConfigError, match="missing required key"):
        VisionInputSpec.from_preprocessing_spec(missing_req)

    valid_batch = VisionImageBatch(
        tensor=torch.rand(2, 1, 32, 64),
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).normalize(norm)
    spec.validate_batch(valid_batch)

    wrong_size = VisionImageBatch(
        tensor=torch.rand(2, 1, 32, 48),
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).normalize(norm)
    with pytest.raises(UVMShapeError):
        spec.validate_batch(wrong_size)

    div_spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        size_divisibility=32,
    )
    with pytest.raises(UVMShapeError):
        div_spec.validate_batch(
            VisionImageBatch(
                tensor=torch.rand(1, 3, 40, 64),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            )
        )


@pytest.mark.unit
def test_from_images_rejects_mismatched_samples() -> None:
    img_a = VisionImage(
        tensor=torch.rand(3, 16, 16),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    img_diff_size = VisionImage(
        tensor=torch.rand(3, 16, 20),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    img_diff_sem = VisionImage(
        tensor=torch.rand(3, 16, 16),
        channel_semantics=ChannelSemantics.BGR,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    img_diff_dtype = VisionImage(
        tensor=torch.rand(3, 16, 16, dtype=torch.float64),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch.from_images([])
    with pytest.raises(UVMShapeError):
        VisionImageBatch.from_images([img_a, img_diff_size])
    with pytest.raises(UVMShapeError):
        VisionImageBatch.from_images([img_a, img_diff_sem])
    with pytest.raises(UVMDataValidationError):
        VisionImageBatch.from_images([img_a, img_diff_dtype])


@pytest.mark.unit
def test_vision_image_device_transfer_and_normalization(device: torch.device) -> None:
    norm = ImageNormalization(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    batch = VisionImageBatch(
        tensor=torch.rand(2, 3, 16, 16),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).to(device)
    assert batch.device == device
    normed = batch.normalize(norm)
    assert normed.device == device
    restored = normed.denormalize()
    assert restored.device == device
    assert torch.allclose(restored.tensor, batch.tensor, atol=1e-6)


@pytest.mark.unit
def test_vision_tensor_ownership_no_blind_clone_and_explicit_isolation() -> None:
    src_img = torch.rand((3, 8, 8), dtype=torch.float32, requires_grad=True)
    img = VisionImage(
        tensor=src_img,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    # Non-cloning ownership preserves exact tensor reference and autograd leaf status
    assert img.tensor is src_img
    assert img.tensor.is_leaf

    img_clone = img.clone()
    assert img_clone.tensor is not src_img
    assert img_clone.tensor.requires_grad
    assert torch.equal(img_clone.tensor, src_img)

    src_batch = torch.rand((2, 3, 8, 8), dtype=torch.float32, requires_grad=True)
    batch = VisionImageBatch(
        tensor=src_batch,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    assert batch.tensor is src_batch
    assert batch.tensor.is_leaf

    # Explicit clone isolates storage from subsequent in-place mutation while preserving autograd
    batch_clone = batch.clone()
    assert batch_clone.tensor is not src_batch
    assert batch_clone.tensor.requires_grad
    batch_clone.tensor.sum().backward()
    assert src_batch.grad is not None and torch.all(torch.isfinite(src_batch.grad))

    # Mutating shared underlying buffer externally is detectable via validate() without lying
    mutable_src = torch.rand((1, 3, 4, 4), dtype=torch.float32)
    shared_view = VisionImageBatch(
        tensor=mutable_src,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    isolated_copy = shared_view.clone()
    mutable_src.fill_(2.5)
    with pytest.raises(UVMDataValidationError):
        shared_view.validate()
    isolated_copy.validate()  # Isolated clone remains valid!

    mutable_single = torch.rand((3, 4, 4), dtype=torch.float32)
    single_view = VisionImage(
        tensor=mutable_single,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    mutable_single.fill_(float("nan"))
    with pytest.raises(UVMNumericalError):
        single_view.validate()


@pytest.mark.unit
def test_vision_clone_non_leaf_autograd_and_storage_isolation() -> None:
    # Single unbatched CHW image backed by a non-leaf tensor with active autograd graph
    root_single = torch.rand((3, 8, 8), dtype=torch.float32, requires_grad=True)
    non_leaf_single = (root_single * 0.5).clamp(0.0, 1.0)
    assert not non_leaf_single.is_leaf
    assert non_leaf_single.grad_fn is not None

    img = VisionImage(
        tensor=non_leaf_single,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    img_clone = img.clone()
    assert not img_clone.tensor.is_leaf
    assert img_clone.tensor.grad_fn is not None
    assert (
        img_clone.tensor.untyped_storage().data_ptr()
        != non_leaf_single.untyped_storage().data_ptr()
    )

    (img_clone.tensor * 2.0).sum().backward()
    assert root_single.grad is not None
    assert torch.allclose(root_single.grad, torch.ones_like(root_single))

    # Batched NCHW image backed by a non-leaf tensor with active autograd graph
    root_batch = torch.rand((2, 3, 8, 8), dtype=torch.float32, requires_grad=True)
    non_leaf_batch = root_batch * 0.25
    assert not non_leaf_batch.is_leaf
    assert non_leaf_batch.grad_fn is not None

    batch = VisionImageBatch(
        tensor=non_leaf_batch,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    batch_clone = batch.clone()
    assert not batch_clone.tensor.is_leaf
    assert batch_clone.tensor.grad_fn is not None
    assert (
        batch_clone.tensor.untyped_storage().data_ptr()
        != non_leaf_batch.untyped_storage().data_ptr()
    )

    (batch_clone.tensor * 4.0).sum().backward()
    assert root_batch.grad is not None
    assert torch.allclose(root_batch.grad, torch.ones_like(root_batch))

    # Confirm cloned storage cannot be altered by mutating source buffer afterwards
    with torch.no_grad():
        expected = batch_clone.tensor.clone()
        non_leaf_batch.zero_()
    assert torch.equal(batch_clone.tensor, expected)


@pytest.mark.unit
def test_nhwc_and_hwc_layouts_explicit_conversions_and_normalization(
    device: torch.device,
) -> None:
    norm = ImageNormalization(mean=(0.4, 0.5, 0.6), std=(0.2, 0.25, 0.3))
    hwc_raw = torch.rand((12, 16, 3), dtype=torch.float32, device=device, requires_grad=True)
    hwc_non_leaf = hwc_raw * 1.0
    img_hwc = VisionImage(
        tensor=hwc_non_leaf,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.HWC,
    )
    assert img_hwc.channels == 3
    assert img_hwc.height == 12
    assert img_hwc.width == 16
    assert img_hwc.spatial_size == (12, 16)

    img_chw = img_hwc.to_chw()
    assert img_chw.layout == ImageLayout.CHW
    assert img_chw.shape == (3, 12, 16)
    assert torch.equal(img_chw.tensor, hwc_non_leaf.permute(2, 0, 1))
    assert torch.equal(img_chw.to_hwc().tensor, hwc_non_leaf)

    # Batched NHWC <-> NCHW, normalization parity, and collation/unbinding
    nhwc_batch = VisionImageBatch.from_images([img_hwc, img_hwc.clone()])
    assert nhwc_batch.layout == ImageLayout.NHWC
    assert nhwc_batch.shape == (2, 12, 16, 3)
    assert nhwc_batch.channels == 3
    assert nhwc_batch.spatial_size == (12, 16)
    assert nhwc_batch.get_image(1).layout == ImageLayout.HWC

    norm_nhwc = nhwc_batch.normalize(norm)
    norm_nchw = nhwc_batch.to_nchw().normalize(norm)
    assert torch.allclose(norm_nhwc.to_nchw().tensor, norm_nchw.tensor, atol=1e-6)
    restored_nhwc = norm_nhwc.denormalize()
    assert restored_nhwc.layout == ImageLayout.NHWC
    assert torch.allclose(restored_nhwc.tensor, nhwc_batch.tensor, atol=1e-6)

    # Autograd flows cleanly across HWC -> NCHW -> denormalize
    restored_nhwc.tensor.sum().backward()
    assert hwc_raw.grad is not None and torch.all(torch.isfinite(hwc_raw.grad))

    # VisionInputSpec(layout=NHWC) validates NHWC and rejects NCHW
    nhwc_spec = nhwc_batch.input_spec(size_divisibility=4)
    assert nhwc_spec.layout == ImageLayout.NHWC
    nhwc_spec.validate_batch(nhwc_batch)
    with pytest.raises(UVMShapeError):
        nhwc_spec.validate_batch(nhwc_batch.to_nchw())

    # Mixing CHW and HWC in from_images fails loudly
    with pytest.raises(UVMShapeError):
        VisionImageBatch.from_images([img_hwc, img_chw])


@pytest.mark.unit
def test_denormalization_clamped_and_unclamped_semantics(device: torch.device) -> None:
    norm = ImageNormalization(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    # 1. Strictly in-range values work cleanly for both clamp modes and preserve boundary grads
    x_exact = torch.tensor([[[0.0, 0.5], [1.0, 0.25]] * 1] * 3, dtype=torch.float32, device=device)
    x_grad_root = x_exact.clone().requires_grad_(True)
    # Affine transform where boundary 0.0 -> -1.0 and 1.0 -> 1.0
    norm_exact = VisionImage(
        tensor=(x_grad_root - 0.5) / 0.5,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=norm,
    )
    denorm_unclamped = norm_exact.denormalize(clamp_to_source_range=False)
    assert denorm_unclamped.range_policy == PixelRangePolicy.FLOAT_0_1
    assert denorm_unclamped.normalization is None
    assert denorm_unclamped.dtype == torch.float32
    assert denorm_unclamped.device == device
    assert denorm_unclamped.layout == ImageLayout.CHW
    assert torch.allclose(denorm_unclamped.tensor, x_exact)
    denorm_unclamped.tensor.sum().backward()
    assert x_grad_root.grad is not None
    assert torch.allclose(x_grad_root.grad, torch.ones_like(x_exact))

    # 2. Tiny FP drift outside source_range: clamped passes; unclamped fails loudly
    # Under mean=0.5, FLOAT_0_1 float32 affine tolerance is 1.4901e-7; -1e-7 is sub-1-ULP drift.
    raw_drift = torch.full((1, 3, 2, 2), -1e-7, dtype=torch.float32, device=device)
    drift_norm_val = (raw_drift - 0.5) / 0.5
    drift_batch = VisionImageBatch(
        tensor=drift_norm_val,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=norm,
    )
    clamped = drift_batch.denormalize(clamp_to_source_range=True)
    assert float(clamped.tensor.min().item()) == 0.0
    assert clamped.range_policy == PixelRangePolicy.FLOAT_0_1
    drift_input_ref = drift_batch.tensor.clone()
    with pytest.raises(UVMDataValidationError, match="clamp_to_source_range=False"):
        drift_batch.denormalize(clamp_to_source_range=False)
    assert torch.equal(drift_batch.tensor, drift_input_ref)

    # 3. Large out-of-range excursion fails loudly for BOTH clamp_to_source_range=True and False
    oob_norm_val = torch.full((3, 2, 2), 2.0, dtype=torch.float32, device=device)
    oob_img = VisionImage(
        tensor=oob_norm_val,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=norm,
    )
    with pytest.raises(UVMDataValidationError, match="exceed"):
        oob_img.denormalize(clamp_to_source_range=True)
    with pytest.raises(UVMDataValidationError, match="clamp_to_source_range=False"):
        oob_img.denormalize(clamp_to_source_range=False)

    # 4. Numerical overflow during denormalization raises UVMNumericalError in both modes
    big_norm = ImageNormalization(mean=(0.0,), std=(1000.0,))
    overflow_img = VisionImage(
        tensor=torch.full((1, 2, 2), 100.0, dtype=torch.float16, device=device),
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=big_norm,
    )
    overflow_batch = overflow_img.to_batch()
    for clamp_flag in (True, False):
        with pytest.raises(UVMNumericalError):
            overflow_img.denormalize(clamp_to_source_range=clamp_flag)
        with pytest.raises(UVMNumericalError):
            overflow_batch.denormalize(clamp_to_source_range=clamp_flag)

    # 5. Non-boolean clamp_to_source_range is rejected loudly
    with pytest.raises(UVMConfigError, match="bool"):
        oob_img.denormalize(clamp_to_source_range="no")  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
@pytest.mark.parametrize(
    ("source_range", "mean", "std", "atol"),
    [
        (PixelRangePolicy.FLOAT_0_1, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), None),
        (PixelRangePolicy.FLOAT_MINUS_1_1, (0.13, -0.27, 0.41), (0.37, 0.63, 0.29), None),
        (PixelRangePolicy.FLOAT_0_255, (123.675, 116.28, 103.53), (58.395, 57.12, 57.375), None),
    ],
)
def test_denormalization_roundtrips_across_all_ranges_and_float_dtypes(
    device: torch.device,
    dtype: torch.dtype,
    source_range: PixelRangePolicy,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    atol: float | None,
) -> None:
    bounds = {
        PixelRangePolicy.FLOAT_0_1: (0.0, 1.0),
        PixelRangePolicy.FLOAT_MINUS_1_1: (-1.0, 1.0),
        PixelRangePolicy.FLOAT_0_255: (0.0, 255.0),
    }
    low, high = bounds[source_range]
    finfo = torch.finfo(dtype)
    eps = float(finfo.eps)
    u = 0.5 * eps
    c_u = u * (3.0 + u * (6.0 + u * (4.0 + u)))
    eta = eps * float(finfo.tiny)
    quantized_mean = [float(v) for v in torch.tensor(mean, dtype=dtype).tolist()]
    max_x = max(abs(low), abs(high))
    scale = max(max_x, 1.0)
    raw_max_diff = max(
        max(abs(low - m_val), abs(high - m_val))
        for m_val in quantized_mean
    )
    affine_tol = max(c_u * min(raw_max_diff, high - low) + u * max_x + 2.0 * eta, eps * scale)
    tol = atol if atol is not None else affine_tol
    norm = ImageNormalization(mean=mean, std=std, source_range=source_range)

    # Include exact bounds low/high + interior ramp on target device
    ramp = torch.linspace(low, high, 12, dtype=dtype, device=device).view(1, 3, 2, 2)
    batch = VisionImageBatch(
        tensor=ramp,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=source_range,
        layout=ImageLayout.NCHW,
    )
    normed = batch.normalize(norm)
    assert normed.dtype == dtype
    assert normed.device == device
    restored = normed.denormalize(clamp_to_source_range=True)
    assert restored.range_policy == source_range
    assert restored.dtype == dtype
    assert restored.device == device
    assert restored.layout == ImageLayout.NCHW
    assert restored.normalization is None
    assert torch.allclose(restored.tensor, ramp, atol=tol, rtol=0.0)

    # Single-image HWC roundtrip preserves layout, dtype, device, and autograd
    hwc_grad_root = ramp[0].permute(1, 2, 0).clone().requires_grad_(True)
    img_hwc = VisionImage(
        tensor=hwc_grad_root,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=source_range,
        layout=ImageLayout.HWC,
    )
    img_restored = img_hwc.normalize(norm).denormalize(clamp_to_source_range=True)
    assert img_restored.layout == ImageLayout.HWC
    assert img_restored.dtype == dtype
    assert img_restored.device == device
    assert torch.allclose(img_restored.tensor, hwc_grad_root.detach(), atol=tol, rtol=0.0)
    img_restored.tensor.sum().backward()
    assert hwc_grad_root.grad is not None and torch.all(torch.isfinite(hwc_grad_root.grad))


@pytest.mark.unit
def test_denormalization_dtype_tolerance_boundaries_and_non_normalized_errors(
    device: torch.device,
) -> None:
    # 1. Exact IEEE-754 tight rejection in float64 (-1e-12) and float32 (-1e-5) under clamp=True
    norm_01 = ImageNormalization(mean=(0.5,), std=(0.5,), source_range=PixelRangePolicy.FLOAT_0_1)
    f64_bad = VisionImage(
        tensor=(torch.full((1, 2, 2), -1e-12, dtype=torch.float64, device=device) - 0.5) / 0.5,
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=norm_01,
    )
    with pytest.raises(UVMDataValidationError, match="exceed"):
        f64_bad.denormalize(clamp_to_source_range=True)

    f32_bad = VisionImage(
        tensor=(torch.full((1, 2, 2), -1e-5, dtype=torch.float32, device=device) - 0.5) / 0.5,
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=norm_01,
    )
    with pytest.raises(UVMDataValidationError, match="exceed"):
        f32_bad.denormalize(clamp_to_source_range=True)

    # 2. Realistic bfloat16 ImageNet boundary drift (underflow ~-1.95e-3) clamps cleanly on True,
    # rejects strictly on False without modifying normalized input tensor
    imagenet = ImageNormalization(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    bf16_zeros = VisionImageBatch(
        tensor=torch.zeros((1, 3, 2, 2), dtype=torch.bfloat16, device=device),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).normalize(imagenet)
    bf16_clamped = bf16_zeros.denormalize(clamp_to_source_range=True)
    assert float(bf16_clamped.tensor.min().item()) >= 0.0
    bf16_ref = bf16_zeros.tensor.clone()
    with pytest.raises(UVMDataValidationError, match="clamp_to_source_range=False"):
        bf16_zeros.denormalize(clamp_to_source_range=False)
    assert torch.equal(bf16_zeros.tensor, bf16_ref)

    # 3. Unclamped valid exact boundaries & large excursion rejection on [-1, 1] and [0, 255]
    for policy, m, s, oob_raw_val in (
        (PixelRangePolicy.FLOAT_MINUS_1_1, (0.0,), (0.5,), -1.25),
        (PixelRangePolicy.FLOAT_0_255, (128.0,), (64.0,), 270.0),
    ):
        exact_norm = ImageNormalization(mean=m, std=s, source_range=policy)
        in_range_img = VisionImage(
            tensor=torch.full((1, 2, 2), m[0], dtype=torch.float32, device=device),
            channel_semantics=ChannelSemantics.GRAYSCALE,
            range_policy=policy,
        )
        ok_unclamped = in_range_img.normalize(exact_norm).denormalize(clamp_to_source_range=False)
        assert ok_unclamped.range_policy == policy
        assert torch.allclose(ok_unclamped.tensor, in_range_img.tensor)

        oob_norm = VisionImage(
            tensor=torch.full(
                (1, 2, 2), (oob_raw_val - m[0]) / s[0], dtype=torch.float32, device=device
            ),
            channel_semantics=ChannelSemantics.GRAYSCALE,
            range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
            normalization=exact_norm,
        )
        for flag in (True, False):
            with pytest.raises(UVMDataValidationError):
                oob_norm.denormalize(clamp_to_source_range=flag)

    # 4. Calling denormalize() on non-normalized policies (incl. UINT8_0_255) fails loudly
    for non_norm_policy, dt in (
        (PixelRangePolicy.UINT8_0_255, torch.uint8),
        (PixelRangePolicy.FLOAT_0_1, torch.float32),
        (PixelRangePolicy.FLOAT_MINUS_1_1, torch.float32),
        (PixelRangePolicy.FLOAT_0_255, torch.float32),
    ):
        non_norm_img = VisionImage(
            tensor=torch.zeros((3, 2, 2), dtype=dt, device=device),
            channel_semantics=ChannelSemantics.RGB,
            range_policy=non_norm_policy,
        )
        with pytest.raises(UVMConfigError, match="normalized_float"):
            non_norm_img.denormalize()
        with pytest.raises(UVMConfigError, match="normalized_float"):
            non_norm_img.to_batch().denormalize()
    u8_img = VisionImage(
        tensor=torch.zeros((3, 2, 2), dtype=torch.uint8, device=device),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.UINT8_0_255,
    )
    with pytest.raises(UVMConfigError, match="source_range"):
        u8_img.normalize(norm_01)


@pytest.mark.unit
def test_denormalization_affine_tolerance_edge_cases_and_subnormal_guards(
    device: torch.device,
) -> None:
    # 1. Horner C(u) must stay strictly non-zero for float64 (where 1.0 + u == 1.0 in binary64)
    f64_eps = float(torch.finfo(torch.float64).eps)
    f64_tol = _denormalization_tolerance(torch.float64, 0.0, 1.0, (0.5,))
    assert f64_tol > f64_eps
    assert f64_tol == pytest.approx(1.25 * f64_eps, rel=1e-12)

    f16_tiny = float(torch.finfo(torch.float16).tiny)

    # 2. Subnormal multiplication with a normal normalized quotient in float16
    x_sub_mul = 2.0**-14 + 3.0 * 2.0**-24
    mean_sub_mul = 2.0**-14
    std_sub_mul = 1.3 * 2.0**-10
    sub_mul_norm = ImageNormalization(
        mean=(mean_sub_mul,),
        std=(std_sub_mul,),
        source_range=PixelRangePolicy.FLOAT_0_1,
    )
    sub_mul_img = VisionImage(
        tensor=torch.full((1, 2, 2), x_sub_mul, dtype=torch.float16, device=device),
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    normed_sub_mul = sub_mul_img.normalize(sub_mul_norm)
    std_sub_mul_t = torch.tensor(sub_mul_norm.std, dtype=torch.float16, device=device).view(
        1, 1, 1
    )
    mul_sub_mul = normed_sub_mul.tensor * std_sub_mul_t
    assert torch.all(normed_sub_mul.tensor.abs() >= f16_tiny)
    assert torch.all((mul_sub_mul.abs() > 0.0) & (mul_sub_mul.abs() < f16_tiny))

    quant_mean_sub_mul = [
        float(v) for v in torch.tensor(sub_mul_norm.mean, dtype=torch.float16).flatten().tolist()
    ]
    tol_sub_mul = _denormalization_tolerance(torch.float16, 0.0, 1.0, quant_mean_sub_mul)
    restored_sub_mul = normed_sub_mul.denormalize(clamp_to_source_range=True)
    assert restored_sub_mul.dtype == torch.float16
    assert restored_sub_mul.device == device
    assert torch.all(torch.isfinite(restored_sub_mul.tensor))
    assert float(restored_sub_mul.tensor.min().item()) >= 0.0
    assert float(restored_sub_mul.tensor.max().item()) <= 1.0
    assert torch.allclose(restored_sub_mul.tensor, sub_mul_img.tensor, atol=tol_sub_mul, rtol=0.0)

    normed_sub_mul_batch = sub_mul_img.to_batch().normalize(sub_mul_norm)
    assert torch.all(normed_sub_mul_batch.tensor.abs() >= f16_tiny)
    restored_sub_mul_batch = normed_sub_mul_batch.denormalize(clamp_to_source_range=True)
    assert restored_sub_mul_batch.dtype == torch.float16
    assert restored_sub_mul_batch.device == device
    assert torch.allclose(
        restored_sub_mul_batch.tensor, sub_mul_img.to_batch().tensor, atol=tol_sub_mul, rtol=0.0
    )
    assert torch.equal(restored_sub_mul_batch.tensor[0], restored_sub_mul.tensor)

    # 3. Normal normalized quotient producing a subnormal multiplication intermediate and
    # a subnormal final restored value in float16 (demonstrates subnormal final result = 2**-24)
    x_sub_add = 2.0**-24
    sub_add_norm = ImageNormalization(
        mean=(2.0**-23,),
        std=(2.0**-10,),
        source_range=PixelRangePolicy.FLOAT_0_1,
    )
    sub_add_img = VisionImage(
        tensor=torch.full((1, 2, 2), x_sub_add, dtype=torch.float16, device=device),
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    normed_sub_add = sub_add_img.normalize(sub_add_norm)
    std_sub_add_t = torch.tensor(sub_add_norm.std, dtype=torch.float16, device=device).view(
        1, 1, 1
    )
    mul_sub_add = normed_sub_add.tensor * std_sub_add_t
    assert torch.all(normed_sub_add.tensor.abs() >= f16_tiny)
    assert torch.all((mul_sub_add.abs() > 0.0) & (mul_sub_add.abs() < f16_tiny))

    quant_mean_sub_add = [
        float(v) for v in torch.tensor(sub_add_norm.mean, dtype=torch.float16).flatten().tolist()
    ]
    tol_sub_add = _denormalization_tolerance(torch.float16, 0.0, 1.0, quant_mean_sub_add)
    restored_sub_add = normed_sub_add.denormalize(clamp_to_source_range=True)
    assert restored_sub_add.dtype == torch.float16
    assert restored_sub_add.device == device
    assert torch.all(
        (restored_sub_add.tensor.abs() > 0.0) & (restored_sub_add.tensor.abs() < f16_tiny)
    )
    assert torch.allclose(restored_sub_add.tensor, sub_add_img.tensor, atol=tol_sub_add, rtol=0.0)
    assert float(restored_sub_add.tensor.min().item()) == pytest.approx(x_sub_add, abs=2.0**-24)

    normed_sub_add_batch = sub_add_img.to_batch().normalize(sub_add_norm)
    assert torch.all(normed_sub_add_batch.tensor.abs() >= f16_tiny)
    restored_sub_add_batch = normed_sub_add_batch.denormalize(clamp_to_source_range=True)
    assert restored_sub_add_batch.dtype == torch.float16
    assert restored_sub_add_batch.device == device
    assert torch.all(
        (restored_sub_add_batch.tensor.abs() > 0.0)
        & (restored_sub_add_batch.tensor.abs() < f16_tiny)
    )
    assert torch.equal(restored_sub_add_batch.tensor[0], restored_sub_add.tensor)

    # 4. bfloat16 FLOAT_0_255 ImageNet bounds: same-dtype vs cross-precision 257 & excursions
    imagenet_255 = ImageNormalization(
        mean=(123.675, 116.28, 103.53),
        std=(58.395, 57.12, 57.375),
        source_range=PixelRangePolicy.FLOAT_0_255,
    )
    mean_bf16 = torch.tensor(imagenet_255.mean, dtype=torch.bfloat16, device=device).view(3, 1, 1)
    std_bf16 = torch.tensor(imagenet_255.std, dtype=torch.bfloat16, device=device).view(3, 1, 1)
    mean_f64 = torch.tensor(imagenet_255.mean, dtype=torch.float64, device=device).view(3, 1, 1)
    std_f64 = torch.tensor(imagenet_255.std, dtype=torch.float64, device=device).view(3, 1, 1)

    for probe_val in (255.0, 256.0, 257.0):
        same_dtype_z = (
            torch.full((3, 2, 2), probe_val, dtype=torch.bfloat16, device=device) - mean_bf16
        ) / std_bf16
        same_img = VisionImage(
            tensor=same_dtype_z,
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
            normalization=imagenet_255,
        )
        clamped_probe = same_img.denormalize(clamp_to_source_range=True)
        assert float(clamped_probe.tensor.max().item()) <= 255.0

    cross_257_z = (
        (torch.full((3, 2, 2), 257.0, dtype=torch.float64, device=device) - mean_f64) / std_f64
    ).to(torch.bfloat16)
    cross_257_img = VisionImage(
        tensor=cross_257_z,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        normalization=imagenet_255,
    )
    with pytest.raises(UVMDataValidationError, match="exceed"):
        cross_257_img.denormalize(clamp_to_source_range=True)

    for bad_val in (258.0, 260.0, 262.0):
        bad_z = (
            torch.full((3, 2, 2), bad_val, dtype=torch.bfloat16, device=device) - mean_bf16
        ) / std_bf16
        bad_img = VisionImage(
            tensor=bad_z,
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
            normalization=imagenet_255,
        )
        with pytest.raises(UVMDataValidationError, match="exceed"):
            bad_img.denormalize(clamp_to_source_range=True)

    # 5. Extreme out-of-range mean must not loosen validation because span is capped to (high - low)
    bf16_capped_tol = _denormalization_tolerance(torch.bfloat16, 0.0, 1.0, (1000.0,))
    assert bf16_capped_tol == pytest.approx(
        _denormalization_tolerance(torch.bfloat16, 0.0, 1.0, (1.0,))
    )
    assert bf16_capped_tol < 0.02
    for dt, bad_excursion in ((torch.bfloat16, -4.0), (torch.float32, -1.220703125e-4)):
        extreme_norm = ImageNormalization(
            mean=(1000.0,),
            std=(1.0,),
            source_range=PixelRangePolicy.FLOAT_0_1,
        )
        extreme_z = (
            torch.full((1, 2, 2), bad_excursion, dtype=dt, device=device)
            - torch.tensor(extreme_norm.mean, dtype=dt, device=device).view(1, 1, 1)
        ) / torch.tensor(extreme_norm.std, dtype=dt, device=device).view(1, 1, 1)
        extreme_img = VisionImage(
            tensor=extreme_z,
            channel_semantics=ChannelSemantics.GRAYSCALE,
            range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
            normalization=extreme_norm,
        )
        with pytest.raises(UVMDataValidationError, match="exceed"):
            extreme_img.denormalize(clamp_to_source_range=True)
