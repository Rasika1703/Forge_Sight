import json

import cv2
import numpy as np
import pytest
import torch

import dataset as ds
from coco_utils import CocoValidationError
from helpers import CLASSES, make_coco_dir


def test_dataset_yields_expected_structure(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=6)
    idx = ds.CocoIndex(coco, tmp_path / "images")
    d = ds.CocoDetectionDataset(idx, idx.valid_ids, ds.PreprocessConfig(img_size=128), return_masks=True)
    s = d[0]
    assert s["image"].shape == (3, 128, 128) and s["image"].dtype == torch.float32
    assert s["boxes"].shape[1] == 4 and len(s["boxes"]) == len(s["labels"]) == len(s["masks"]) == 1
    assert s["labels"].dtype == torch.int64
    assert (s["boxes"][:, 2] > s["boxes"][:, 0]).all() and (s["boxes"] <= 128).all() and (s["boxes"] >= 0).all()
    # each mask lies inside its box (rasterisation tolerance of 1px)
    x1, y1, x2, y2 = s["boxes"][0].tolist()
    ys, xs = np.where(s["masks"][0].numpy() > 0)
    assert xs.min() >= x1 - 1 and xs.max() + 1 <= x2 + 1 and ys.min() >= y1 - 1 and ys.max() + 1 <= y2 + 1


def test_clean_dataset_boxes_match_gt_without_augmentation(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=3, size=(320, 240))
    data = json.loads(coco.read_text())
    idx = ds.CocoIndex(coco, tmp_path / "images")
    d = ds.CocoDetectionDataset(idx, idx.valid_ids, ds.PreprocessConfig(img_size=256))
    m = ds.letterbox_matrix(320, 240, 256)
    ann = [a for a in data["annotations"] if a["image_id"] == 1][0]
    x, y, w, h = ann["bbox"]
    expected = ds.transform_points(m, np.array([[x, y], [x + w, y + h]])).ravel()
    assert np.allclose(d[0]["boxes"][0].numpy(), expected, atol=1e-3)


def test_augmentation_is_reproducible_and_epoch_dependent(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=4)
    idx = ds.CocoIndex(coco, tmp_path / "images")
    mk = lambda seed: ds.CocoDetectionDataset(idx, idx.valid_ids, augment=True, seed=seed)
    a, b = mk(1), mk(1)
    assert torch.equal(a[2]["image"], b[2]["image"]) and torch.equal(a[2]["boxes"], b[2]["boxes"])
    a.set_epoch(5)
    assert not torch.equal(a[2]["image"], b[2]["image"])


def test_collate_and_loader_batches(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=10)
    train, val, idx = ds.build_dataloaders(
        coco, tmp_path / "images", ds.PreprocessConfig(img_size=128), batch_size=4, val_fraction=0.3, seed=1
    )
    batch = next(iter(train))
    assert batch["image"].shape[1:] == (3, 128, 128)
    assert isinstance(batch["boxes"], list) and len(batch["boxes"]) == batch["image"].shape[0]
    assert len(train.dataset) + len(val.dataset) == 10
    assert idx.cat_names == CLASSES


def test_corrupt_missing_and_mismatched_images_are_dropped(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=6)
    img_dir = tmp_path / "images"
    (img_dir / "img_000.jpg").write_bytes(b"not an image")  # corrupt
    (img_dir / "img_001.jpg").unlink()  # missing
    cv2.imwrite(str(img_dir / "img_002.jpg"), np.zeros((50, 50, 3), np.uint8))  # wrong size
    idx = ds.CocoIndex(coco, img_dir)
    assert set(idx.dropped) == {1, 2, 3}
    assert "missing" in idx.dropped[2] and "mismatch" in idx.dropped[3]
    assert idx.valid_ids == [4, 5, 6]
    with pytest.raises(ds.DataError):
        ds.CocoDetectionDataset(idx, [1])


def test_all_images_invalid_raises(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=2)
    for p in (tmp_path / "images").glob("*.jpg"):
        p.unlink()
    with pytest.raises(ds.DataError):
        ds.CocoIndex(coco, tmp_path / "images")


def test_invalid_coco_blocks_dataset_construction(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=2)
    data = json.loads(coco.read_text())
    data["annotations"][0]["bbox"] = [0, 0, -5, 10]
    coco.write_text(json.dumps(data))
    with pytest.raises(CocoValidationError):
        ds.CocoIndex(coco, tmp_path / "images")


def test_image_with_no_annotations_yields_empty_targets(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=3)
    data = json.loads(coco.read_text())
    data["annotations"] = [a for a in data["annotations"] if a["image_id"] != 1]
    coco.write_text(json.dumps(data))
    idx = ds.CocoIndex(coco, tmp_path / "images")
    s = ds.CocoDetectionDataset(idx, idx.valid_ids)[0]
    assert s["boxes"].shape == (0, 4) and s["labels"].shape == (0,)


def test_read_image_rejects_garbage(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"\x00\x01")
    with pytest.raises(ds.DataError):
        ds.read_image(bad)
    with pytest.raises(ds.DataError):
        ds.read_image(tmp_path / "nope.jpg")
