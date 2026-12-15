"""Unit tests for Vision v0.2-C1 I/O, EXIF alignment, metadata flags, transforms, and collation."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import ClassVocabulary
from uvm.data.vision import (
    CROWD_METADATA_KEY,
    DIFFICULT_METADATA_KEY,
    EXIF_ORIENTATION_TAG,
    CollatedClassificationBatch,
    CollatedDetectionBatch,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    apply_sample_pipeline,
    attach_detection_flags_metadata,
    collate_classification_samples,
    collate_detection_samples,
    decode_image_file,
    extract_detection_flags,
    inspect_image_header,
    load_json_mapping,
    load_jsonl_records,
    load_yaml_mapping,
    make_detection_collate_fn,
    parse_safe_xml_file,
    resolve_safe_path,
    transform_boxes_for_exif,
)
from uvm.ops.fcos import generate_grid_points
from uvm.vision import (
    AdaptedClassificationSample,
    AdaptedDetectionSample,
    ChannelSemantics,
    DetectionAnnotation,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionImage,
    VisionInputSpec,
)


def _write_exif_png_with_marker_box(
    path: Path,
    *,
    raw_size: tuple[int, int],
    marker_xyxy: tuple[int, int, int, int],
    orientation: int,
) -> None:
    h_raw, w_raw = raw_size
    arr = np.zeros((h_raw, w_raw, 3), dtype=np.uint8)
    arr[:, :, 2] = 40  # Dark blue background
    x1, y1, x2, y2 = marker_xyxy
    arr[y1:y2, x1:x2, :] = np.array([255, 0, 0], dtype=np.uint8)  # Bright red target box
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = orientation
    img = Image.fromarray(arr, mode="RGB")
    img.save(path, format="PNG", exif=exif)


@pytest.mark.unit
def test_safe_paths_and_structured_parsers(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    (root / "images").mkdir(parents=True)
    img_file = root / "images" / "a.png"
    img_file.write_bytes(b"png")

    resolved, rel = resolve_safe_path(root, "images/a.png")
    assert resolved == img_file.resolve()
    assert rel == "images/a.png"

    for bad_rel in ("/etc/passwd", "../secret.png", "images/../../secret.png", "C:\\x.png", ""):
        with pytest.raises(UVMDataValidationError):
            resolve_safe_path(root, bad_rel, must_exist=False)

    with pytest.raises(UVMDataValidationError):
        resolve_safe_path(root, "images/missing.png", must_exist=True)

    nan_json = root / "bad.json"
    nan_json.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(UVMDataValidationError):
        load_json_mapping(nan_json)

    bad_jsonl = root / "bad.jsonl"
    bad_jsonl.write_text('{"ok": 1}\n{"bad": Infinity}\n', encoding="utf-8")
    with pytest.raises(UVMDataValidationError, match="line 2"):
        load_jsonl_records(bad_jsonl)

    xxe_xml = root / "xxe.xml"
    xxe_xml.write_text(
        '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><annotation/>',
        encoding="utf-8",
    )
    with pytest.raises(UVMDataValidationError, match="DOCTYPE"):
        parse_safe_xml_file(xxe_xml)

    ok_xml = root / "ok.xml"
    ok_xml.write_text("<annotation><size><width>10</width></size></annotation>", encoding="utf-8")
    elem = parse_safe_xml_file(ok_xml)
    assert elem.tag == "annotation"

    yaml_file = root / "data.yaml"
    yaml_file.write_text("names:\n  0: person\n  1: helmet\n", encoding="utf-8")
    parsed_yaml = load_yaml_mapping(yaml_file)
    assert parsed_yaml["names"] == {0: "person", 1: "helmet"}


@pytest.mark.unit
@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exif_orientation_all_eight_tags_align_pixels_and_boxes(
    tmp_path: Path, orientation: int
) -> None:
    raw_size = (12, 20)  # Asymmetric height=12, width=20
    raw_box = (2, 1, 7, 4)  # Asymmetric non-centered box: x in [2,7), y in [1,4)
    img_path = tmp_path / f"orient_{orientation}.png"
    _write_exif_png_with_marker_box(
        img_path, raw_size=raw_size, marker_xyxy=raw_box, orientation=orientation
    )

    hdr_raw, hdr_post, hdr_orient = inspect_image_header(img_path, apply_exif_transpose=True)
    assert hdr_raw == raw_size
    assert hdr_orient == orientation
    expected_post = (20, 12) if orientation in {5, 6, 7, 8} else (12, 20)
    assert hdr_post == expected_post

    decoded = decode_image_file(
        img_path, channel_semantics=ChannelSemantics.RGB, apply_exif_transpose=True
    )
    assert decoded.raw_size == raw_size
    assert decoded.post_size == expected_post

    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.UINT8_0_255,
        layout=ImageLayout.NCHW,
    )
    boxes_t = torch.tensor([list(raw_box)], dtype=torch.float32)
    labels_t = torch.tensor([0], dtype=torch.int64)
    img_out, ann_out, valid_reg = apply_sample_pipeline(
        decoded,
        input_spec=spec,
        apply_exif_transpose=True,
        exif_annotation_space="raw_pixels",
        resize_mode="none",
        target_size=None,
        letterbox_alignment="center",
        interpolation="bilinear",
        pad_value=0.0,
        recorded_size=raw_size,
        raw_boxes=boxes_t,
        raw_labels=labels_t,
    )
    assert ann_out is not None
    assert img_out.spatial_size == expected_post
    assert ann_out.image_size == expected_post
    assert valid_reg == (0, 0, expected_post[1], expected_post[0])

    # Confirm transformed box covers exact bright-red marker pixels after EXIF rotate.
    expected_boxes, _ = transform_boxes_for_exif(
        boxes_t, raw_size=raw_size, orientation=orientation
    )
    assert torch.allclose(ann_out.boxes.boxes, expected_boxes)
    tx1, ty1, tx2, ty2 = (int(v) for v in ann_out.boxes.boxes[0].tolist())
    marker_patch = img_out.tensor[:, ty1:ty2, tx1:tx2]
    assert int(marker_patch[0].min().item()) == 255
    assert int(marker_patch[1].max().item()) == 0
    assert int(marker_patch[2].max().item()) == 0
    # Total red pixel count equals original box area 5 * 3 = 15 (zero leakage outside box).
    all_red = (img_out.tensor[0] == 255) & (img_out.tensor[1] == 0) & (img_out.tensor[2] == 0)
    assert int(all_red.sum().item()) == 15

    # If display_oriented size was wrongly recorded while raw_pixels is selected on swap tags:
    if orientation in {5, 6, 7, 8}:
        with pytest.raises(UVMDataValidationError):
            apply_sample_pipeline(
                decoded,
                input_spec=spec,
                apply_exif_transpose=True,
                exif_annotation_space="raw_pixels",
                resize_mode="none",
                target_size=None,
                letterbox_alignment="center",
                interpolation="bilinear",
                pad_value=0.0,
                recorded_size=expected_post,
                raw_boxes=boxes_t,
                raw_labels=labels_t,
            )


@pytest.mark.unit
def test_resize_and_letterbox_box_alignment(tmp_path: Path) -> None:
    img_path = tmp_path / "letterbox.png"
    _write_exif_png_with_marker_box(
        img_path, raw_size=(20, 40), marker_xyxy=(4, 2, 14, 12), orientation=1
    )
    decoded = decode_image_file(img_path, channel_semantics=ChannelSemantics.RGB)
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    boxes_t = torch.tensor([[4.0, 2.0, 14.0, 12.0]], dtype=torch.float32)
    labels_t = torch.tensor([0], dtype=torch.int64)

    # Letterbox (20, 40) -> (40, 40): aspect scale = 1.0 -> scaled (20, 40), center pad y=+10.
    img_c, ann_c, region_c = apply_sample_pipeline(
        decoded,
        input_spec=spec,
        apply_exif_transpose=True,
        exif_annotation_space="raw_pixels",
        resize_mode="letterbox",
        target_size=(40, 40),
        letterbox_alignment="center",
        interpolation="nearest",
        pad_value=0.5,
        recorded_size=(20, 40),
        raw_boxes=boxes_t,
        raw_labels=labels_t,
    )
    assert ann_c is not None
    assert img_c.spatial_size == (40, 40)
    assert region_c == (0, 10, 40, 30)
    assert torch.allclose(ann_c.boxes.boxes, torch.tensor([[4.0, 12.0, 14.0, 22.0]]))
    # Top padding row uses exact configured pad_value=0.5
    assert torch.allclose(img_c.tensor[:, 0, :], torch.full((3, 40), 0.5))

    # Top-left letterbox -> pad_top=0, pad_left=0
    _, ann_tl, region_tl = apply_sample_pipeline(
        decoded,
        input_spec=spec,
        apply_exif_transpose=True,
        exif_annotation_space="raw_pixels",
        resize_mode="letterbox",
        target_size=(40, 40),
        letterbox_alignment="top_left",
        interpolation="nearest",
        pad_value=0.0,
        recorded_size=(20, 40),
        raw_boxes=boxes_t,
        raw_labels=labels_t,
    )
    assert ann_tl is not None
    assert region_tl == (0, 0, 40, 20)
    assert torch.allclose(ann_tl.boxes.boxes, torch.tensor([[4.0, 2.0, 14.0, 12.0]]))


@pytest.mark.unit
def test_detection_annotation_metadata_flags_contract_and_roundtrip() -> None:
    boxes = torch.tensor([[1.0, 2.0, 10.0, 12.0], [15.0, 5.0, 25.0, 20.0]], dtype=torch.float32)
    labels = torch.tensor([0, 1], dtype=torch.int64)
    meta = attach_detection_flags_metadata(
        {"source": "test"},
        num_objects=2,
        is_difficult=[True, False],
        is_crowd=[False, True],
    )
    assert meta[DIFFICULT_METADATA_KEY] == [True, False]
    assert meta[CROWD_METADATA_KEY] == [False, True]

    ann = DetectionAnnotation.from_tensors(boxes, labels, image_size=(32, 32), metadata=meta)
    diff_t, crowd_t = extract_detection_flags(ann)
    assert torch.equal(diff_t, torch.tensor([True, False], dtype=torch.bool))
    assert torch.equal(crowd_t, torch.tensor([False, True], dtype=torch.bool))

    restored = DetectionAnnotation.from_dict(ann.to_dict())
    r_diff, r_crowd = extract_detection_flags(restored)
    assert torch.equal(r_diff, diff_t)
    assert torch.equal(r_crowd, crowd_t)

    # Missing flags default to all-False without altering DetectionAnnotation invariants.
    plain_ann = DetectionAnnotation.from_tensors(boxes, labels, image_size=(32, 32))
    p_diff, p_crowd = extract_detection_flags(plain_ann)
    assert torch.equal(p_diff, torch.zeros((2,), dtype=torch.bool))
    assert torch.equal(p_crowd, torch.zeros((2,), dtype=torch.bool))

    # Reject non-bool ints (0/1), wrong counts, and difficult+crowd on same object.
    with pytest.raises(UVMDataValidationError):
        attach_detection_flags_metadata(None, num_objects=2, is_difficult=[1, 0])  # type: ignore[list-item]
    with pytest.raises(UVMDataValidationError):
        attach_detection_flags_metadata(None, num_objects=2, is_difficult=[True])
    with pytest.raises(UVMDataValidationError):
        attach_detection_flags_metadata(
            None, num_objects=2, is_difficult=[True, False], is_crowd=[True, False]
        )


@pytest.mark.unit
def test_collation_config_and_padded_valid_region_contract() -> None:
    norm = ImageNormalization(
        mean=(0.5, 0.25, 0.0),
        std=(0.5, 0.5, 0.25),
        source_range=PixelRangePolicy.FLOAT_0_1,
    )
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        layout=ImageLayout.NCHW,
        normalization=norm,
        size_divisibility=32,
    )
    cfg = VisionCollationConfig(
        input_spec=spec, pad_to_max=True, pad_to_divisible=32, pad_value=0.0
    )
    roundtrip = VisionCollationConfig.from_dict(cfg.to_dict())
    assert roundtrip == cfg
    assert roundtrip.compute_hash() == cfg.compute_hash()

    img1 = VisionImage(
        torch.ones((3, 26, 30), dtype=torch.float32),
        ChannelSemantics.RGB,
        PixelRangePolicy.FLOAT_0_1,
        metadata={"image_id": "a"},
    ).normalize(norm)
    img2 = VisionImage(
        torch.full((3, 40, 20), 0.5, dtype=torch.float32),
        ChannelSemantics.RGB,
        PixelRangePolicy.FLOAT_0_1,
        metadata={"image_id": "b"},
    ).normalize(norm)

    # Strict uniform collation rejects mismatched sizes by default.
    with pytest.raises(UVMShapeError):
        collate_classification_samples(
            [
                AdaptedClassificationSample(img1, 0),
                AdaptedClassificationSample(img2, 1),
            ]
        )

    # Classification padded batch checks
    cls_batch = collate_classification_samples(
        [
            AdaptedClassificationSample(img1, 0),
            AdaptedClassificationSample(img2, 1),
        ],
        config=cfg,
    )
    assert cls_batch.has_padding is True
    assert cls_batch.images.spatial_size == (64, 32)
    assert cls_batch.original_sizes == ((26, 30), (40, 20))
    assert cls_batch.valid_regions == ((0, 0, 30, 26), (0, 0, 20, 40))
    assert cls_batch.valid_pixel_mask.shape == (2, 64, 32)
    assert bool(cls_batch.valid_pixel_mask[0, :26, :30].all().item())
    assert not bool(cls_batch.valid_pixel_mask[0, 26:, :].any().item())
    assert not bool(cls_batch.valid_pixel_mask[0, :, 30:].any().item())
    # Padded normalized pixel matches (pad_value - mean) / std = (-0.5/0.5, -0.25/0.5, 0.0)
    expected_pad = torch.tensor([-1.0, -0.5, 0.0], dtype=torch.float32)
    assert torch.allclose(cls_batch.images.tensor[0, :, 63, 31], expected_pad)

    # Detection padded batch checks: boxes preserve exact pixel coordinates & FCOS valid-region map.
    box_orig_0 = torch.tensor([[2.0, 3.0, 20.0, 24.0]], dtype=torch.float32)
    ann_0 = DetectionAnnotation.from_tensors(
        box_orig_0,
        torch.tensor([1], dtype=torch.int64),
        image_size=(26, 30),
        metadata={"is_difficult": [True], "is_crowd": [False]},
    )
    ann_1 = DetectionAnnotation.empty(image_size=(40, 20))
    det_fn = make_detection_collate_fn(config=cfg)
    with pytest.raises(UVMShapeError):
        collate_detection_samples(
            [
                AdaptedDetectionSample(img1, ann_0),
                AdaptedDetectionSample(img2, ann_1),
            ]
        )
    det_batch = det_fn(
        [
            AdaptedDetectionSample(img1, ann_0),
            AdaptedDetectionSample(img2, ann_1),
        ]
    )
    assert det_batch.images.spatial_size == (64, 32)
    assert det_batch.targets.annotations[0].image_size == (64, 32)
    assert torch.equal(det_batch.targets.annotations[0].boxes.boxes, box_orig_0)
    assert torch.equal(det_batch.gt_is_difficult[0], torch.tensor([True]))
    assert torch.equal(det_batch.gt_is_crowd[0], torch.tensor([False]))
    assert torch.equal(det_batch.gt_is_ignored[0], torch.tensor([True]))

    # Verify future FCOS grid-point separation of padded pixels from valid pixels.
    pts, _ = generate_grid_points(((8, 4), (4, 2), (2, 1)), (8, 16, 32))
    vx0, vy0, vx1, vy1 = det_batch.valid_regions[0]  # (0, 0, 30, 26) on (64, 32)
    point_valid = (
        (pts[:, 0] >= vx0) & (pts[:, 0] < vx1) & (pts[:, 1] >= vy0) & (pts[:, 1] < vy1)
    )
    # Stride-32 points: y_idx=1 gives py=48 >= 26 (padded row), y_idx=0 gives py=16 < 26 (valid)
    assert bool(point_valid[-2].item()) is True
    assert bool(point_valid[-1].item()) is False

    # Reject mismatched preproc config vs VisionInputSpec divisibility
    with pytest.raises(UVMConfigError):
        VisionImagePreprocessingConfig(input_spec=spec, resize_mode="direct", target_size=(64, 48))

    vocab = ClassVocabulary(("bg", "obj"))
    det_batch.validate_against_vocabulary(vocab)
    cls_batch.validate_against_vocabulary(vocab)


@pytest.mark.unit
def test_valid_pixel_mask_region_consistency_and_pickle(tmp_path: Path) -> None:
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    # 1. Ordinary uniform images pass in both classification and detection batches.
    ord_img = VisionImage(
        torch.ones((3, 16, 24), dtype=torch.float32),
        ChannelSemantics.RGB,
        PixelRangePolicy.FLOAT_0_1,
    )
    ord_ann = DetectionAnnotation.from_tensors(
        torch.tensor([[2.0, 2.0, 10.0, 12.0]], dtype=torch.float32),
        torch.tensor([0], dtype=torch.int64),
        image_size=(16, 24),
    )
    ord_cls = collate_classification_samples(
        [AdaptedClassificationSample(ord_img, 0), AdaptedClassificationSample(ord_img, 1)]
    )
    ord_det = collate_detection_samples(
        [AdaptedDetectionSample(ord_img, ord_ann), AdaptedDetectionSample(ord_img, ord_ann)]
    )
    assert bool(ord_cls.valid_pixel_mask.all().item())
    assert bool(ord_det.valid_pixel_mask.all().item())

    # 2. Letterboxed image metadata valid_region propagates through uniform and padded collation.
    lb_path = tmp_path / "lb.png"
    _write_exif_png_with_marker_box(
        lb_path, raw_size=(20, 40), marker_xyxy=(4, 2, 14, 12), orientation=1
    )
    decoded = decode_image_file(lb_path, channel_semantics=ChannelSemantics.RGB)
    lb_img, lb_ann, lb_region = apply_sample_pipeline(
        decoded,
        input_spec=spec,
        apply_exif_transpose=True,
        exif_annotation_space="raw_pixels",
        resize_mode="letterbox",
        target_size=(40, 40),
        letterbox_alignment="center",
        interpolation="nearest",
        pad_value=0.0,
        recorded_size=(20, 40),
        raw_boxes=torch.tensor([[4.0, 2.0, 14.0, 12.0]], dtype=torch.float32),
        raw_labels=torch.tensor([0], dtype=torch.int64),
    )
    assert lb_ann is not None
    lb_img = VisionImage(
        tensor=lb_img.tensor,
        channel_semantics=lb_img.channel_semantics,
        range_policy=lb_img.range_policy,
        layout=lb_img.layout,
        normalization=lb_img.normalization,
        metadata={**dict(lb_img.metadata), "valid_region": list(lb_region)},
    )
    lb_cls = collate_classification_samples(
        [AdaptedClassificationSample(lb_img, 0)], pad_to_divisible=32
    )
    lb_det = collate_detection_samples(
        [AdaptedDetectionSample(lb_img, lb_ann)], pad_to_divisible=32
    )
    assert lb_cls.images.spatial_size == (64, 64)
    assert lb_cls.valid_regions == ((0, 10, 40, 30),)
    assert lb_det.valid_regions == ((0, 10, 40, 30),)
    assert not bool(lb_det.valid_pixel_mask[0, :10, :].any().item())
    assert bool(lb_det.valid_pixel_mask[0, 10:30, :40].all().item())
    assert not bool(lb_det.valid_pixel_mask[0, 30:, :].any().item())

    # 3. Existing pickle roundtrip stays valid on both batch types.
    assert torch.equal(pickle.loads(pickle.dumps(lb_cls)).valid_pixel_mask, lb_cls.valid_pixel_mask)
    assert torch.equal(pickle.loads(pickle.dumps(lb_det)).valid_pixel_mask, lb_det.valid_pixel_mask)

    # 4. Corrupt masks rejected on both CollatedClassificationBatch and CollatedDetectionBatch:
    # (a) All-false mask with non-empty valid_region
    all_false_mask = torch.zeros_like(lb_cls.valid_pixel_mask)
    with pytest.raises(UVMDataValidationError):
        CollatedClassificationBatch(
            images=lb_cls.images,
            labels=lb_cls.labels,
            original_sizes=lb_cls.original_sizes,
            valid_regions=lb_cls.valid_regions,
            valid_pixel_mask=all_false_mask,
            image_ids=lb_cls.image_ids,
            collation_config=lb_cls.collation_config,
        )
    with pytest.raises(UVMDataValidationError):
        CollatedDetectionBatch(
            images=lb_det.images,
            targets=lb_det.targets,
            original_sizes=lb_det.original_sizes,
            valid_regions=lb_det.valid_regions,
            valid_pixel_mask=all_false_mask,
            gt_is_difficult=lb_det.gt_is_difficult,
            gt_is_crowd=lb_det.gt_is_crowd,
            gt_is_ignored=lb_det.gt_is_ignored,
            collation_config=lb_det.collation_config,
        )

    # (b) True pixels outside declared valid_region (including shifted total_true == area)
    outside_true_mask = lb_cls.valid_pixel_mask.clone()
    outside_true_mask[0, 0, 0] = True
    swapped_mask = lb_cls.valid_pixel_mask.clone()
    swapped_mask[0, 10, 0] = False
    swapped_mask[0, 0, 0] = True
    for bad_mask in (outside_true_mask, swapped_mask):
        with pytest.raises(UVMDataValidationError):
            CollatedClassificationBatch(
                images=lb_cls.images,
                labels=lb_cls.labels,
                original_sizes=lb_cls.original_sizes,
                valid_regions=lb_cls.valid_regions,
                valid_pixel_mask=bad_mask,
                image_ids=lb_cls.image_ids,
                collation_config=lb_cls.collation_config,
            )
        with pytest.raises(UVMDataValidationError):
            CollatedDetectionBatch(
                images=lb_det.images,
                targets=lb_det.targets,
                original_sizes=lb_det.original_sizes,
                valid_regions=lb_det.valid_regions,
                valid_pixel_mask=bad_mask,
                gt_is_difficult=lb_det.gt_is_difficult,
                gt_is_crowd=lb_det.gt_is_crowd,
                gt_is_ignored=lb_det.gt_is_ignored,
                collation_config=lb_det.collation_config,
            )
