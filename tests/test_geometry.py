import numpy as np
import pytest

import dataset as ds
from dataset import PreprocessConfig


def _rect_image(w=200, h=120, box=(40, 30, 100, 80)):
    """Image with a filled rectangle covering continuous box [x1,x2) x [y1,y2)."""
    img = np.zeros((h, w, 3), np.uint8)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = 255
    return img, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)


def _pixel_bbox(img):
    mask = img[..., 0] > 128
    ys, xs = np.where(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def test_letterbox_box_matches_pixels():
    img, poly = _rect_image()
    m = ds.letterbox_matrix(200, 120, 256)
    out = ds.warp_image(img, m, 256)
    boxes, keep, _ = ds.transform_annotations([[poly]], m, 256, 256, 0.1, 1)
    px = _pixel_bbox(out)
    assert keep.all()
    assert np.allclose(boxes[0], px, atol=1.0), (boxes[0], px)


@pytest.mark.parametrize("seed", range(8))
def test_random_affine_box_matches_warped_pixels(seed):
    """Polygon-derived box must coincide with the box of the warped pixels."""
    cfg = PreprocessConfig(img_size=256, rotate_deg=25, hflip_prob=0.5, translate_frac=0.05, scale_range=(0.8, 1.1))
    img, poly = _rect_image()
    rng = np.random.default_rng(seed)
    m = ds.letterbox_matrix(200, 120, 256) @ ds.random_affine_matrix(rng, 200, 120, cfg)
    out = ds.warp_image(img, m, 256)
    boxes, keep, _ = ds.transform_annotations([[poly]], m, 256, 256, 0.01, 1)
    assert keep.all()
    assert np.allclose(boxes[0], _pixel_bbox(out), atol=2.0), (boxes[0], _pixel_bbox(out))


def test_mask_polygon_agrees_with_warped_mask():
    cfg = PreprocessConfig(rotate_deg=30)
    img, poly = _rect_image()
    rng = np.random.default_rng(3)
    m = ds.letterbox_matrix(200, 120, 256) @ ds.random_affine_matrix(rng, 200, 120, cfg)
    warped = ds.warp_image(img, m, 256)[..., 0] > 128
    _, _, polys = ds.transform_annotations([[poly]], m, 256, 256, 0.01, 1)
    raster = ds.rasterize_masks(polys, 256, 256)[0].astype(bool)
    iou = (warped & raster).sum() / (warped | raster).sum()
    assert iou > 0.95, iou


def test_hflip_exact():
    m = ds.hflip_matrix(200)
    pts = ds.transform_points(m, np.array([[10.0, 5.0], [60.0, 50.0]]))
    assert np.allclose(pts, [[190, 5], [140, 50]])


def test_invertibility():
    m = ds.random_affine_matrix(np.random.default_rng(1), 200, 120, PreprocessConfig())
    pts = np.random.default_rng(2).uniform(0, 100, (20, 2))
    back = ds.transform_points(np.linalg.inv(m), ds.transform_points(m, pts))
    assert np.allclose(back, pts)


def test_box_leaving_frame_is_dropped_and_partial_is_clipped():
    poly_out = np.array([[300, 10], [340, 10], [340, 50], [300, 50]], float)
    poly_half = np.array([[236, 10], [276, 10], [276, 50], [236, 50]], float)
    boxes, keep, _ = ds.transform_annotations([[poly_out], [poly_half]], np.eye(3), 256, 256, 0.25, 2)
    assert keep.tolist() == [False, True]
    assert boxes[0].tolist() == [236, 10, 256, 50]


def test_min_visibility_threshold():
    poly = np.array([[246, 10], [286, 10], [286, 50], [246, 50]], float)  # 25% visible
    _, keep, _ = ds.transform_annotations([[poly]], np.eye(3), 256, 256, 0.5, 2)
    assert not keep.any()


def test_box_only_annotation_uses_corners():
    polys = ds.annotation_polygons({"bbox": [10, 20, 30, 40], "segmentation": []})
    assert polys[0].tolist() == [[10, 20], [40, 20], [40, 60], [10, 60]]


def test_normalize_roundtrip():
    cfg = PreprocessConfig()
    img = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    back = ds.denormalize_image(ds.normalize_image(img, cfg), cfg)
    assert np.abs(back[..., ::-1].astype(int) - img.astype(int)).max() <= 1


def test_split_deterministic_and_disjoint():
    a = ds.split_image_ids(range(1, 51), 0.2, 7)
    b = ds.split_image_ids(range(1, 51), 0.2, 7)
    assert a == b and not set(a[0]) & set(a[1]) and len(a[1]) == 10
