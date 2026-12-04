import json
import math

import pytest

import audit_tools as at
from coco_utils import CocoBuilder


def _ctx(tmp_path, boxes, metrics=None, cats=("a", "b", "c"), size=(1000, 1000)):
    """boxes: list of (category_name, (x, y, w, h))"""
    b = CocoBuilder(list(cats), "t")
    iid = b.add_image("x.jpg", *size)
    for name, bb in boxes:
        b.add_annotation(iid, b.category_id(name), bb)
    p = tmp_path / "c.json"
    b.save(p)
    mp = None
    if metrics is not None:
        mp = tmp_path / "m.jsonl"
        mp.write_text("\n".join(json.dumps(m) for m in metrics))
    return at.AuditContext(p, mp)


def test_area_stats_exact(tmp_path):
    ctx = _ctx(tmp_path, [("a", (0, 0, 10, 10)), ("a", (0, 0, 20, 20)), ("b", (0, 0, 30, 10))])
    r = at.compute_bbox_area_stats(ctx)
    assert r["n_annotations"] == 3 and r["box_area_px"]["min"] == 100 and r["box_area_px"]["max"] == 400
    assert r["per_category"]["a"]["box_area_px"]["mean"] == 250
    assert r["per_category"]["b"]["box_area_px"]["median"] == 300
    assert at.compute_bbox_area_stats(ctx, "A")["n_annotations"] == 2  # case-insensitive
    assert "error" in at.compute_bbox_area_stats(ctx, "nope")


def test_small_box_detection_by_each_criterion(tmp_path):
    ctx = _ctx(
        tmp_path, [("a", (0, 0, 500, 500)), ("a", (0, 0, 3, 200)), ("b", (10, 10, 20, 20)), ("c", (0, 0, 100, 100))]
    )
    r = at.find_small_boxes(ctx, min_rel_area=0.001, min_side_px=8)
    ids = {e["annotation_id"] for e in r["smallest_examples"]}
    # id2: min side 3 (<8); id3: rel_area 0.0004 (<0.001); id1/id4 fine
    assert ids == {2, 3} and r["n_flagged"] == 2 and r["fraction_flagged"] == 0.5
    assert r["smallest_examples"][0]["box_area_px"] <= r["smallest_examples"][1]["box_area_px"]
    assert at.find_small_boxes(ctx, min_rel_area=0, min_side_px=0)["n_flagged"] == 0


def test_robust_outlier_flagged_even_if_above_absolute_thresholds(tmp_path):
    boxes = [("a", (0, 0, 200 + i % 5, 200 + i % 3)) for i in range(20)] + [("a", (0, 0, 20, 20))]
    ctx = _ctx(tmp_path, boxes)
    r = at.find_small_boxes(ctx, min_rel_area=0.0, min_side_px=1)
    assert r["n_flagged"] == 1 and "outlier" in r["smallest_examples"][0]["reasons"][0]


def test_class_imbalance_exact(tmp_path):
    ctx = _ctx(tmp_path, [("a", (0, 0, 10, 10))] * 12 + [("b", (0, 0, 10, 10))] * 3)
    r = at.analyze_class_imbalance(ctx)
    assert r["per_class"]["a"]["count"] == 12 and r["per_class"]["c"]["count"] == 0
    assert r["imbalance_ratio_max_over_min"] == 4.0 and r["severity"] == "moderate"
    assert r["classes_with_zero_annotations"] == ["c"]
    p = [12 / 15, 3 / 15]
    expected = -sum(x * math.log(x) for x in p) / math.log(3)
    assert r["normalized_entropy"] == pytest.approx(expected, abs=1e-4)


def test_balanced_vs_severe(tmp_path):
    bal = _ctx(tmp_path, [("a", (0, 0, 9, 9)), ("b", (0, 0, 9, 9)), ("c", (0, 0, 9, 9))])
    assert at.analyze_class_imbalance(bal)["severity"] == "mild/balanced"
    sev = _ctx(tmp_path, [("a", (0, 0, 9, 9))] * 20 + [("b", (0, 0, 9, 9))])
    assert at.analyze_class_imbalance(sev)["severity"] == "severe"


def test_integrity_checks(tmp_path):
    ctx = _ctx(tmp_path, [("a", (0, 0, 10, 10)), ("a", (0, 0, 10, 10)), ("b", (0, 0, 500, 5))])
    r = at.check_annotation_integrity(ctx)
    assert r["n_duplicate_boxes"] == 1 and r["n_extreme_aspect_ratio_gt20"] == 1 and r["n_out_of_bounds"] == 0
    assert r["n_images_without_annotations"] == 0


def test_parse_reports_schema_problems(tmp_path):
    ctx = _ctx(tmp_path, [("a", (0, 0, 10, 10))])
    doc = json.loads(ctx.coco_path.read_text())
    doc["annotations"][0]["category_id"] = 77
    ctx.coco_path.write_text(json.dumps(doc))
    r = at.parse_coco_annotations(ctx)
    assert not r["schema_valid"] and any("category_id" in e for e in r["schema_errors"])


def _rows(train, val, maps=None):
    return [
        {"epoch": i + 1, "train_total": t, "val_total": v, "val_map50": (maps[i] if maps else 0.0), "lr": 1e-3}
        for i, (t, v) in enumerate(zip(train, val))
    ]


def test_metrics_detects_overfitting(tmp_path):
    rows = _rows([5, 4, 3, 2, 1.5, 1.0], [5, 4.2, 3.5, 3.8, 4.5, 5.2])
    r = at.analyze_training_metrics(_ctx(tmp_path, [("a", (0, 0, 9, 9))], rows))
    assert r["best_val_loss"] == {"epoch": 3, "value": 3.5}
    assert any("overfitting" in f for f in r["findings"])
    assert r["final_generalisation_gap_val_minus_train"] == pytest.approx(4.2)


def test_metrics_detects_plateau_and_nan_and_healthy(tmp_path):
    plateau = at.analyze_training_metrics(
        _ctx(tmp_path, [("a", (0, 0, 9, 9))], _rows([2] * 6, [2.0, 2.001, 2.0, 2.002, 2.0, 2.001]))
    )
    assert any("plateau" in f for f in plateau["findings"])
    nan_rows = _rows([2, 1.5, 1.2], [2, 1.6, 1.4])
    nan_rows[2]["val_total"] = None
    assert any(
        "non-finite" in f
        for f in at.analyze_training_metrics(_ctx(tmp_path, [("a", (0, 0, 9, 9))], nan_rows))["findings"]
    )
    healthy = at.analyze_training_metrics(
        _ctx(
            tmp_path,
            [("a", (0, 0, 9, 9))],
            _rows([5, 4, 3, 2.5, 2, 1.8], [5.1, 4.2, 3.4, 2.9, 2.5, 2.3], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        )
    )
    assert healthy["findings"] == ["no automatic warning triggered"]


def test_execute_tool_dispatch_and_errors(tmp_path):
    ctx = _ctx(tmp_path, [("a", (0, 0, 10, 10))])
    assert "per_class" in at.execute_tool("analyze_class_imbalance", {}, ctx)
    assert "error" in at.execute_tool("rm_rf", {}, ctx)
    assert "error" in at.execute_tool("analyze_training_metrics", {}, ctx)  # no metrics loaded
    r = at.execute_tool("find_small_boxes", {"min_rel_area": "garbage", "max_examples": 9999}, ctx)
    assert r["criteria"]["min_rel_area"] == 0.002  # invalid input falls back to default
    assert {s["name"] for s in at.TOOL_SPECS} == set(at.TOOLS)
