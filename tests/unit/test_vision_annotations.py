"""Unit and device portability tests for object-detection annotation contracts."""

from __future__ import annotations

import pytest
import torch

from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.schema import ClassVocabulary
from uvm.vision import (
    BoundingBoxes,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    DetectionAnnotation,
    DetectionBatch,
    PixelRangePolicy,
    VisionImageBatch,
    convert_box_format,
    denormalize_boxes,
    normalize_boxes,
)


@pytest.mark.unit
def test_explicit_box_format_and_coordinate_conversions_roundtrip() -> None:
    xyxy = torch.tensor(
        [
            [10.0, 20.0, 50.0, 80.0],
            [0.0, 0.0, 100.0, 200.0],
            [25.5, 40.5, 75.5, 90.5],
        ],
        dtype=torch.float64,
    )
    xywh = convert_box_format(xyxy, src_format=BoxFormat.XYXY, dst_format=BoxFormat.XYWH)
    expected_xywh = torch.tensor(
        [
            [10.0, 20.0, 40.0, 60.0],
            [0.0, 0.0, 100.0, 200.0],
            [25.5, 40.5, 50.0, 50.0],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(xywh, expected_xywh)

    cxcywh = convert_box_format(xywh, src_format=BoxFormat.XYWH, dst_format=BoxFormat.CXCYWH)
    expected_cxcywh = torch.tensor(
        [
            [30.0, 50.0, 40.0, 60.0],
            [50.0, 100.0, 100.0, 200.0],
            [50.5, 65.5, 50.0, 50.0],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(cxcywh, expected_cxcywh)

    back_xyxy = convert_box_format(cxcywh, src_format=BoxFormat.CXCYWH, dst_format=BoxFormat.XYXY)
    assert torch.allclose(back_xyxy, xyxy)

    # Explicit normalize / denormalize against (H=200, W=100)
    norm_xyxy = normalize_boxes(xyxy, image_size=(200, 100), box_format=BoxFormat.XYXY)
    expected_norm = torch.tensor(
        [
            [0.10, 0.10, 0.50, 0.40],
            [0.0, 0.0, 1.0, 1.0],
            [0.255, 0.2025, 0.755, 0.4525],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(norm_xyxy, expected_norm)
    denorm_xyxy = denormalize_boxes(norm_xyxy, image_size=(200, 100), box_format=BoxFormat.XYXY)
    assert torch.allclose(denorm_xyxy, xyxy)


@pytest.mark.unit
def test_bounding_boxes_validation_and_canonical_storage() -> None:
    cxcywh_norm = torch.tensor([[0.5, 0.5, 0.4, 0.2], [0.25, 0.75, 0.5, 0.5]], dtype=torch.float32)
    bb_norm = BoundingBoxes.from_tensor(
        cxcywh_norm,
        image_size=(100, 200),
        box_format=BoxFormat.CXCYWH,
        coordinate_system=CoordinateSystem.NORMALIZED,
    )
    assert bb_norm.box_format == BoxFormat.XYXY
    assert bb_norm.is_normalized
    assert not bb_norm.is_absolute
    assert bb_norm.num_boxes == 2
    assert torch.allclose(
        bb_norm.boxes,
        torch.tensor([[0.3, 0.4, 0.7, 0.6], [0.0, 0.5, 0.5, 1.0]]),
        atol=1e-6,
    )
    bb_abs = bb_norm.to_absolute()
    assert bb_abs.is_absolute
    assert torch.allclose(
        bb_abs.boxes,
        torch.tensor([[60.0, 40.0, 140.0, 60.0], [0.0, 50.0, 100.0, 100.0]]),
        atol=1e-4,
    )
    assert torch.allclose(
        bb_abs.areas(),
        torch.tensor([80.0 * 20.0, 100.0 * 50.0]),
        atol=1e-2,
    )
    exported_cxcywh = bb_abs.to_format(
        BoxFormat.CXCYWH, coordinate_system=CoordinateSystem.NORMALIZED
    )
    assert torch.allclose(exported_cxcywh, cxcywh_norm, atol=1e-5)

    # Direct constructor rejects non-XYXY without explicit from_tensor conversion
    with pytest.raises(UVMConfigError):
        BoundingBoxes(
            boxes=cxcywh_norm,
            image_size=(100, 200),
            coordinate_system=CoordinateSystem.NORMALIZED,
            box_format=BoxFormat.CXCYWH,
        )


@pytest.mark.unit
def test_invalid_boxes_and_numerical_edge_cases_fail_loudly() -> None:
    # Bad shapes
    with pytest.raises(UVMShapeError):
        BoundingBoxes(torch.tensor([1.0, 2.0, 3.0, 4.0]), image_size=(10, 10))
    with pytest.raises(UVMShapeError):
        BoundingBoxes(torch.zeros((2, 3)), image_size=(10, 10))
    # Non-float dtype
    with pytest.raises(UVMDataValidationError):
        BoundingBoxes(torch.tensor([[0, 0, 5, 5]], dtype=torch.int64), image_size=(10, 10))
    # NaN / Inf -> UVMNumericalError
    with pytest.raises(UVMNumericalError):
        BoundingBoxes(torch.tensor([[0.0, 0.0, float("nan"), 5.0]]), image_size=(10, 10))
    with pytest.raises(UVMNumericalError):
        BoundingBoxes(torch.tensor([[0.0, 0.0, float("inf"), 5.0]]), image_size=(10, 10))
    # Zero-width, zero-height, inverted XYXY
    for bad_xyxy in (
        [[2.0, 2.0, 2.0, 5.0]],  # zero width
        [[2.0, 5.0, 6.0, 5.0]],  # zero height
        [[6.0, 2.0, 2.0, 5.0]],  # inverted x
        [[2.0, 6.0, 6.0, 2.0]],  # inverted y
        [[-0.1, 1.0, 5.0, 5.0]],  # negative x_min
        [[1.0, -0.1, 5.0, 5.0]],  # negative y_min
        [[1.0, 1.0, 10.1, 5.0]],  # exceeds W=10
        [[1.0, 1.0, 5.0, 10.1]],  # exceeds H=10
    ):
        with pytest.raises(UVMDataValidationError):
            BoundingBoxes(torch.tensor(bad_xyxy, dtype=torch.float32), image_size=(10, 10))

    # Normalized out-of-bounds
    with pytest.raises(UVMDataValidationError):
        BoundingBoxes(
            torch.tensor([[0.2, 0.2, 1.01, 0.8]], dtype=torch.float32),
            image_size=(100, 100),
            coordinate_system=CoordinateSystem.NORMALIZED,
        )
    # Invalid XYWH and CXCYWH before conversion
    with pytest.raises(UVMDataValidationError):
        BoundingBoxes.from_tensor(
            torch.tensor([[5.0, 5.0, 0.0, 4.0]]),
            image_size=(20, 20),
            box_format=BoxFormat.XYWH,
        )
    with pytest.raises(UVMDataValidationError):
        BoundingBoxes.from_tensor(
            torch.tensor([[0.1, 0.5, 0.4, 0.4]]),  # cx - w/2 = -0.1 < 0
            image_size=(100, 100),
            box_format=BoxFormat.CXCYWH,
            coordinate_system=CoordinateSystem.NORMALIZED,
        )
    # Bad image_size
    with pytest.raises(UVMConfigError):
        BoundingBoxes.empty(image_size=(0, 10))
    with pytest.raises(UVMConfigError):
        BoundingBoxes.empty(image_size=(True, 10))  # type: ignore[arg-type]


@pytest.mark.unit
def test_detection_annotation_empty_multi_object_immutability_and_serialization() -> None:
    vocab = ClassVocabulary(("person", "car", "dog"))

    # Empty annotation
    empty_ann = DetectionAnnotation.empty(image_size=(64, 128), image_id="neg_0")
    assert empty_ann.is_empty
    assert empty_ann.num_objects == 0
    assert empty_ann.boxes.boxes.shape == (0, 4)
    assert empty_ann.labels.shape == (0,)
    empty_ann.validate_against_vocabulary(vocab)

    # Multi-object normalized input explicitly converted to canonical (XYXY, ABSOLUTE)
    raw_boxes = torch.tensor([[0.1, 0.2, 0.4, 0.6], [0.5, 0.5, 0.2, 0.3]], dtype=torch.float32)
    raw_labels = torch.tensor([0, 2], dtype=torch.int32)
    ann = DetectionAnnotation.from_tensors(
        raw_boxes,
        raw_labels,
        image_size=(100, 200),
        box_format=BoxFormat.XYWH,
        coordinate_system=CoordinateSystem.NORMALIZED,
        image_id=42,
        num_classes=3,
        metadata={"split": "val"},
    )
    assert ann.num_objects == 2
    assert ann.labels.dtype == torch.int64
    assert ann.boxes.is_absolute
    assert torch.allclose(
        ann.boxes.boxes,
        torch.tensor([[20.0, 20.0, 100.0, 80.0], [100.0, 50.0, 140.0, 80.0]]),
        atol=1e-4,
    )
    ann.validate_against_vocabulary(vocab)

    # Mutating caller tensors afterwards cannot corrupt validated annotation
    raw_boxes.fill_(999.0)
    raw_labels.fill_(-5)
    assert float(ann.boxes.boxes.max().item()) <= 140.1
    assert int(ann.labels.min().item()) == 0
    with pytest.raises(TypeError):
        ann.metadata["split"] = "tampered"  # type: ignore[index]

    # Passing NORMALIZED BoundingBoxes directly to DetectionAnnotation is rejected
    norm_bb = ann.to_normalized_boxes()
    with pytest.raises(UVMDataValidationError):
        DetectionAnnotation(boxes=norm_bb, labels=torch.tensor([0, 1]))

    # Label errors
    with pytest.raises(UVMShapeError):
        DetectionAnnotation(boxes=ann.boxes, labels=torch.tensor([0]))
    with pytest.raises(UVMDataValidationError):
        DetectionAnnotation(boxes=ann.boxes, labels=torch.tensor([0, -1]))
    with pytest.raises(UVMDataValidationError):
        DetectionAnnotation(boxes=ann.boxes, labels=torch.tensor([0, 1], dtype=torch.bool))
    with pytest.raises(UVMDataValidationError):
        DetectionAnnotation(boxes=ann.boxes, labels=torch.tensor([0, 3]), num_classes=3)

    # JSON serialization roundtrip (batch with empty + multi-object)
    batch = DetectionBatch.from_annotations([empty_ann, ann])
    assert batch.batch_size == 2
    assert batch.total_objects == 2
    assert batch.num_objects_per_image == (0, 2)
    restored_batch = DetectionBatch.from_dict(batch.to_dict())
    assert restored_batch.num_objects_per_image == (0, 2)
    assert torch.equal(restored_batch.annotations[1].labels, ann.labels)
    assert torch.allclose(restored_batch.annotations[1].boxes.boxes, ann.boxes.boxes)


@pytest.mark.unit
def test_detection_batch_image_alignment_and_device_transfer(device: torch.device) -> None:
    imgs = VisionImageBatch(
        tensor=torch.rand(2, 3, 64, 128),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    ).to(device)
    ann0 = DetectionAnnotation.empty(image_size=(64, 128), device="cpu")
    ann1 = DetectionAnnotation.from_tensors(
        torch.tensor([[8.0, 10.0, 32.0, 40.0]]),
        torch.tensor([1]),
        image_size=(64, 128),
    )
    det_batch = DetectionBatch.from_annotations([ann0, ann1]).to(device)
    assert det_batch.device == device
    det_batch.validate_against_image_batch(imgs)

    # Spatial mismatch fails
    wrong_size_ann = DetectionAnnotation.empty(image_size=(32, 128), device=device)
    bad_det = DetectionBatch.from_annotations([det_batch.annotations[0], wrong_size_ann])
    with pytest.raises(UVMShapeError):
        bad_det.validate_against_image_batch(imgs)

    # Device mismatch caught cleanly on CUDA hosts
    if device.type == "cuda":
        with pytest.raises(UVMDeviceError):
            DetectionBatch.from_annotations([ann0, ann1]).validate_against_image_batch(imgs)
        with pytest.raises(UVMDeviceError):
            DetectionAnnotation(
                boxes=ann1.boxes.to(device),
                labels=torch.tensor([1], device="cpu"),
            )


@pytest.mark.unit
def test_vocabulary_compatibility_enforces_num_classes_and_empty_annotations() -> None:
    vocab_3 = ClassVocabulary(("cat", "dog", "bird"))
    vocab_5 = ClassVocabulary(("cat", "dog", "bird", "car", "tree"))

    # Fitting labels (0, 1 <= 2), but incompatible declared num_classes=5 -> MUST fail!
    fitting_ann_mismatch = DetectionAnnotation.from_tensors(
        torch.tensor([[1.0, 1.0, 8.0, 8.0], [10.0, 10.0, 20.0, 20.0]]),
        torch.tensor([0, 1]),
        image_size=(32, 32),
        num_classes=5,
    )
    fitting_ann_mismatch.validate_against_vocabulary(vocab_5)
    with pytest.raises(UVMDataValidationError, match="num_classes=5"):
        fitting_ann_mismatch.validate_against_vocabulary(vocab_3)

    # Empty annotation with incompatible num_classes=5 -> MUST fail against vocab_3!
    empty_mismatch = DetectionAnnotation.empty(image_size=(32, 32), num_classes=5)
    empty_mismatch.validate_against_vocabulary(vocab_5)
    with pytest.raises(UVMDataValidationError, match="num_classes=5"):
        empty_mismatch.validate_against_vocabulary(vocab_3)

    # Empty annotation with compatible num_classes=3 passes
    empty_match = DetectionAnnotation.empty(image_size=(32, 32), num_classes=3)
    empty_match.validate_against_vocabulary(vocab_3)

    # DetectionBatch enforces compatibility even on batches containing empty/fitting annotations
    batch_mixed = DetectionBatch.from_annotations([empty_mismatch])
    with pytest.raises(UVMDataValidationError, match="num_classes=5"):
        batch_mixed.validate_against_vocabulary(vocab_3)

    batch_fitting = DetectionBatch.from_annotations([empty_match, fitting_ann_mismatch])
    with pytest.raises(UVMDataValidationError, match="num_classes=5"):
        batch_fitting.validate_against_vocabulary(vocab_3)


@pytest.mark.unit
def test_detection_annotation_strict_metadata_deserialization() -> None:
    base_ann = DetectionAnnotation.empty(image_size=(32, 32), metadata={"split": "test"})
    valid_payload = base_ann.to_dict()
    restored = DetectionAnnotation.from_dict(valid_payload)
    assert dict(restored.metadata) == {"split": "test"}

    # Missing metadata key -> default empty Mapping
    missing_meta = dict(valid_payload)
    missing_meta.pop("metadata")
    assert dict(DetectionAnnotation.from_dict(missing_meta).metadata) == {}

    # Explicit None -> default empty Mapping
    none_meta = dict(valid_payload, metadata=None)
    assert dict(DetectionAnnotation.from_dict(none_meta).metadata) == {}

    # Invalid falsy & non-mapping metadata MUST fail with UVMConfigError (no silent `{}`)
    for bad_meta in ([], "", False, 0, (), True, 42, "invalid", {1: "non_str_key"}):
        bad_payload = dict(valid_payload, metadata=bad_meta)
        with pytest.raises(UVMConfigError):
            DetectionAnnotation.from_dict(bad_payload)


@pytest.mark.unit
def test_box_conversion_functions_strict_geometry_and_precision() -> None:
    # Empty (0, 4) boxes remain valid across all conversion helpers
    empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
    for src_fmt in (BoxFormat.XYXY, BoxFormat.XYWH, BoxFormat.CXCYWH):
        for dst_fmt in (BoxFormat.XYXY, BoxFormat.XYWH, BoxFormat.CXCYWH):
            out = convert_box_format(empty_boxes, src_format=src_fmt, dst_format=dst_fmt)
            assert out.shape == (0, 4)
        assert normalize_boxes(empty_boxes, image_size=(64, 128), box_format=src_fmt).shape == (
            0,
            4,
        )
        assert denormalize_boxes(
            empty_boxes, image_size=(64, 128), box_format=src_fmt
        ).shape == (0, 4)

    # convert_box_format rejects non-positive extents in every source format (incl. same format)
    for src_fmt, bad_box in (
        (BoxFormat.XYXY, [[5.0, 2.0, 5.0, 8.0]]),
        (BoxFormat.XYXY, [[2.0, 8.0, 6.0, 4.0]]),
        (BoxFormat.XYWH, [[2.0, 2.0, 0.0, 4.0]]),
        (BoxFormat.XYWH, [[2.0, 2.0, 4.0, -1.0]]),
        (BoxFormat.CXCYWH, [[5.0, 5.0, 0.0, 4.0]]),
        (BoxFormat.CXCYWH, [[5.0, 5.0, 4.0, -2.0]]),
    ):
        bad_t = torch.tensor(bad_box, dtype=torch.float32)
        with pytest.raises(UVMDataValidationError):
            convert_box_format(bad_t, src_format=src_fmt, dst_format=src_fmt)
        with pytest.raises(UVMDataValidationError):
            convert_box_format(bad_t, src_format=src_fmt, dst_format=BoxFormat.XYXY)

    # normalize_boxes enforces absolute [0, W] x [0, H] canvas without clamping
    for fmt, bad_abs in (
        (BoxFormat.XYXY, [[-1.0, 0.0, 10.0, 10.0]]),
        (BoxFormat.XYXY, [[0.0, 0.0, 101.0, 10.0]]),
        (BoxFormat.XYWH, [[90.0, 10.0, 15.0, 10.0]]),
        (BoxFormat.CXCYWH, [[2.0, 5.0, 10.0, 4.0]]),  # cx - w/2 = -3.0 < 0
    ):
        with pytest.raises(UVMDataValidationError):
            normalize_boxes(
                torch.tensor(bad_abs, dtype=torch.float32),
                image_size=(50, 100),
                box_format=fmt,
            )

    # denormalize_boxes enforces normalized [0, 1] x [0, 1] canvas without clamping
    for fmt, bad_norm in (
        (BoxFormat.XYXY, [[-0.01, 0.0, 0.5, 0.5]]),
        (BoxFormat.XYXY, [[0.2, 0.2, 1.05, 0.8]]),
        (BoxFormat.XYWH, [[0.8, 0.2, 0.25, 0.3]]),
        (BoxFormat.CXCYWH, [[0.9, 0.5, 0.3, 0.2]]),  # cx + w/2 = 1.05 > 1.0
    ):
        with pytest.raises(UVMDataValidationError):
            denormalize_boxes(
                torch.tensor(bad_norm, dtype=torch.float32),
                image_size=(50, 100),
                box_format=fmt,
            )

    # Verify precision preservation for float16 and float32 CXCYWH <-> XYXY roundtrip
    cxcywh_f16 = torch.tensor([[0.5, 0.5, 0.4, 0.2]], dtype=torch.float16)
    bb_f16 = BoundingBoxes.from_tensor(
        cxcywh_f16,
        image_size=(100, 200),
        box_format=BoxFormat.CXCYWH,
        coordinate_system=CoordinateSystem.NORMALIZED,
    )
    assert bb_f16.dtype == torch.float16
    assert torch.allclose(
        bb_f16.to_absolute().boxes,
        torch.tensor([[60.0, 40.0, 140.0, 60.0]], dtype=torch.float16),
        atol=0.5,
    )


@pytest.mark.unit
def test_mutated_negative_and_out_of_range_detection_labels_fail_vocabulary_check() -> None:
    vocab = ClassVocabulary(("cat", "dog", "bird"))
    ann = DetectionAnnotation.from_tensors(
        torch.tensor([[2.0, 2.0, 12.0, 14.0], [15.0, 15.0, 25.0, 28.0]]),
        torch.tensor([0, 2]),
        image_size=(32, 32),
        num_classes=3,
    )
    ann.validate_against_vocabulary(vocab)

    # Mutate label in place to negative -> validate_against_vocabulary MUST fail
    ann.labels[0] = -1
    with pytest.raises(UVMDataValidationError, match="non-negative"):
        ann.validate_against_vocabulary(vocab)
    with pytest.raises(UVMDataValidationError, match="non-negative"):
        DetectionBatch.from_annotations([ann]).validate_against_vocabulary(vocab)

    # Mutate label in place to >= vocabulary.num_classes -> MUST fail
    ann.labels[0] = 3
    with pytest.raises(UVMDataValidationError, match="out of range|exceeds"):
        ann.validate_against_vocabulary(vocab)


@pytest.mark.unit
def test_empty_boxes_reject_invalid_tolerance_consistently() -> None:
    empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
    empty_labels = torch.zeros((0,), dtype=torch.int64)
    for bad_tol in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(UVMConfigError):
            BoundingBoxes(empty_boxes, image_size=(32, 32), tolerance=bad_tol)
        with pytest.raises(UVMConfigError):
            BoundingBoxes.from_tensor(
                empty_boxes,
                image_size=(32, 32),
                box_format=BoxFormat.CXCYWH,
                tolerance=bad_tol,
            )
        with pytest.raises(UVMConfigError):
            DetectionAnnotation.from_tensors(
                empty_boxes, empty_labels, image_size=(32, 32), tolerance=bad_tol
            )
        with pytest.raises(UVMConfigError):
            normalize_boxes(empty_boxes, image_size=(32, 32), tolerance=bad_tol)
        with pytest.raises(UVMConfigError):
            denormalize_boxes(empty_boxes, image_size=(32, 32), tolerance=bad_tol)


@pytest.mark.unit
def test_float64_working_precision_low_precision_large_coords_and_autograd(
    device: torch.device,
) -> None:
    # 1. float16 large image_size (>65504 max fp16) would overflow scale if computed in fp16!
    norm_f16 = torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 0.5, 0.5]], dtype=torch.float16).to(
        device
    )
    denorm_f16 = denormalize_boxes(
        norm_f16, image_size=(70000, 70000), box_format=BoxFormat.XYXY
    )
    assert denorm_f16.dtype == torch.float16
    assert denorm_f16.device == device
    assert torch.all(torch.isfinite(denorm_f16))
    expected_f16 = torch.tensor([0.0, 0.0, 35000.0, 35000.0], dtype=torch.float16, device=device)
    assert torch.allclose(denorm_f16[0], expected_f16)

    # 2. Boundary-touching large canvas boxes across fp16 / bf16 / fp32 / fp64 & all formats
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        cxcywh = torch.tensor([[2048.0, 2048.0, 4096.0, 4096.0]], dtype=dt, device=device)
        xyxy_out = convert_box_format(
            cxcywh, src_format=BoxFormat.CXCYWH, dst_format=BoxFormat.XYXY
        )
        assert xyxy_out.dtype == dt
        assert xyxy_out.device == device
        assert torch.allclose(
            xyxy_out, torch.tensor([[0.0, 0.0, 4096.0, 4096.0]], dtype=dt, device=device)
        )

        # Large absolute boundary-touching box in BoundingBoxes.from_tensor
        bb = BoundingBoxes.from_tensor(
            cxcywh,
            image_size=(4098, 4098),
            box_format=BoxFormat.CXCYWH,
            coordinate_system=CoordinateSystem.ABSOLUTE,
        )
        assert bb.dtype == dt
        assert bb.device == device
        normed = bb.to_normalized()
        assert normed.dtype == dt
        reabs = normed.to_absolute()
        assert reabs.dtype == dt

    # 3. Autograd gradient flow and non-clamping preserved across format & scale conversions
    raw_cxcywh = torch.tensor(
        [[25.0, 30.0, 10.0, 20.0]], dtype=torch.float32, device=device, requires_grad=True
    )
    scaled_in = raw_cxcywh * 1.0  # non-leaf with grad_fn
    xyxy_grad = convert_box_format(
        scaled_in, src_format=BoxFormat.CXCYWH, dst_format=BoxFormat.XYXY
    )
    assert xyxy_grad.dtype == torch.float32
    assert xyxy_grad.device == device
    norm_grad = normalize_boxes(xyxy_grad, image_size=(100, 100), box_format=BoxFormat.XYXY)
    denorm_grad = denormalize_boxes(norm_grad, image_size=(100, 100), box_format=BoxFormat.XYXY)
    denorm_grad.sum().backward()
    assert raw_cxcywh.grad is not None and torch.allclose(
        raw_cxcywh.grad, torch.tensor([[2.0, 2.0, 0.0, 0.0]], device=device), atol=1e-6
    )


@pytest.mark.unit
def test_bounding_boxes_mutation_safety_and_boundary_revalidation(device: torch.device) -> None:
    vocab = ClassVocabulary(("obj",))
    bb_valid = BoundingBoxes(
        torch.tensor([[4.0, 8.0, 20.0, 24.0]], dtype=torch.float32, device=device),
        image_size=(64, 64),
    )
    bb_valid.validate()
    assert bb_valid.to_dict()["boxes"] == [[4.0, 8.0, 20.0, 24.0]]

    # Autograd behavior preserved across validate()-guarded methods
    grad_src = torch.tensor(
        [[4.0, 8.0, 20.0, 24.0]], dtype=torch.float32, device=device, requires_grad=True
    )
    bb_grad = BoundingBoxes(grad_src, image_size=(64, 64))
    assert bb_grad.boxes.requires_grad
    area_loss = bb_grad.areas().sum()
    area_loss.backward()
    assert grad_src.grad is not None and torch.all(torch.isfinite(grad_src.grad))

    # Mutate exposed tensor in place -> inverted geometry (x_max < x_min)
    with torch.no_grad():
        bb_valid.boxes[0] = torch.tensor([30.0, 8.0, 10.0, 24.0], device=device)

    for call in (
        bb_valid.validate,
        bb_valid.to_dict,
        bb_valid.to_normalized,
        bb_valid.areas,
        lambda: bb_valid.to_format(BoxFormat.XYWH),
        lambda: DetectionAnnotation(boxes=bb_valid, labels=torch.tensor([0], device=device)),
    ):
        with pytest.raises(UVMDataValidationError):
            call()
    # Mutated tensor was not silently repaired or clamped
    assert float(bb_valid.boxes[0, 0].item()) == 30.0

    # Mutate Annotation/Batch boxes AFTER construction -> beyond canvas bounds (W=64)
    ann = DetectionAnnotation.from_tensors(
        torch.tensor([[4.0, 8.0, 20.0, 24.0]], dtype=torch.float32, device=device),
        torch.tensor([0], device=device),
        image_size=(64, 64),
    )
    img_batch = VisionImageBatch(
        tensor=torch.rand((1, 3, 64, 64), device=device),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
    )
    det_batch = DetectionBatch.from_annotations([ann])
    det_batch.validate_against_image_batch(img_batch)

    with torch.no_grad():
        ann.boxes.boxes[0, 2] = 96.0  # exceeds width=64

    for boundary_call in (
        ann.validate,
        ann.to_dict,
        ann.to_normalized_boxes,
        lambda: ann.export_boxes(box_format=BoxFormat.XYXY),
        lambda: ann.validate_against_vocabulary(vocab),
        lambda: det_batch.validate_against_image_batch(img_batch),
        det_batch.to_dict,
    ):
        with pytest.raises(UVMDataValidationError):
            boundary_call()
    assert float(ann.boxes.boxes[0, 2].item()) == 96.0
