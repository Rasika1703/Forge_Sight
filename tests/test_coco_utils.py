import copy
import json

import pytest

import coco_utils as cu
from helpers import make_coco_dir


@pytest.fixture()
def doc(tmp_path):
    return json.loads(make_coco_dir(tmp_path, n_images=3).read_text())


def test_valid_document_passes_and_pycocotools_agrees(tmp_path):
    from pycocotools.coco import COCO

    path = make_coco_dir(tmp_path, n_images=4)
    assert cu.validate_coco(json.loads(path.read_text())).ok
    api = COCO(str(path))  # independent reference implementation
    assert len(api.getImgIds()) == 4 and len(api.getCatIds()) == 3
    assert api.annToMask(api.loadAnns(api.getAnnIds())[0]).sum() > 0


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        (lambda d: d.pop("images"), "images"),
        (lambda d: d["annotations"][0].update(bbox=[1, 2, 3]), "bbox"),
        (lambda d: d["annotations"][0].update(bbox=[1, 2, 0, 5]), "non-positive"),
        (lambda d: d["annotations"][0].update(bbox=[0, 0, 9999, 10]), "exceeds image"),
        (lambda d: d["annotations"][0].update(image_id=999), "image_id"),
        (lambda d: d["annotations"][0].update(category_id=999), "category_id"),
        (lambda d: d["annotations"][1].update(id=d["annotations"][0]["id"]), "duplicate annotation"),
        (lambda d: d["images"][0].update(width=0), "positive"),
        (lambda d: d["images"][1].update(id=d["images"][0]["id"]), "duplicate image"),
        (lambda d: d["annotations"][0].update(segmentation=[[1, 2, 3, 4]]), "segmentation"),
        (lambda d: d["annotations"][0].update(area=-1), "area"),
        (lambda d: d["annotations"][0].update(bbox=[float("nan"), 0, 5, 5]), "bbox"),
        (lambda d: d["categories"].append(copy.deepcopy(d["categories"][0])), "duplicate category"),
        (lambda d: d["annotations"][0].update(iscrowd=2), "iscrowd"),
    ],
)
def test_each_violation_is_detected(doc, mutate, fragment):
    mutate(doc)
    rep = cu.validate_coco(doc)
    assert not rep.ok and any(fragment in e for e in rep.errors), rep.errors


def test_area_mismatch_is_warning_for_box_only(doc):
    a = doc["annotations"][0]
    a["segmentation"] = []
    a["area"] = a["bbox"][2] * a["bbox"][3] * 3
    rep = cu.validate_coco(doc)
    assert rep.ok and any("area" in w for w in rep.warnings)


def test_polygon_area_shoelace():
    assert cu.polygon_area([0, 0, 10, 0, 10, 5, 0, 5]) == pytest.approx(50.0)


def test_builder_refuses_to_save_invalid(tmp_path):
    b = cu.CocoBuilder(["a"], "t")
    iid = b.add_image("x.jpg", 100, 100)
    b.add_annotation(iid, 1, (90, 90, 50, 50))  # exceeds image
    with pytest.raises(cu.CocoValidationError):
        b.save(tmp_path / "o.json")
    assert not (tmp_path / "o.json").exists()


def test_check_images_detects_missing_and_corrupt(tmp_path):
    path = make_coco_dir(tmp_path, n_images=3)
    (tmp_path / "images" / "img_000.jpg").write_bytes(b"junk")
    (tmp_path / "images" / "img_001.jpg").unlink()
    rep = cu.validate_coco(json.loads(path.read_text()), tmp_path / "images", check_images=True)
    assert any("cannot decode" in e for e in rep.errors) and any("not found" in e for e in rep.errors)


def test_load_coco_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        cu.load_coco(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError):
        cu.load_coco(bad)
