"""Deterministic dataset / training audit tools exposed to the LLM.

Every function here is plain Python over the parsed COCO dictionary or the
metrics rows -- no LLM involved -- so results are exact and unit-testable.
``TOOL_SPECS`` describes them in the JSON-schema format used for LLM tool
calling, and :func:`execute_tool` is the single dispatch point the agent uses.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from coco_utils import load_coco, validate_coco

logger = logging.getLogger(__name__)


# =========================================================================== context
@dataclass
class AuditContext:
    """Paths to the audited artefacts; parsed lazily and cached."""

    coco_path: Path
    metrics_path: Optional[Path] = None
    _coco: Optional[dict[str, Any]] = field(default=None, repr=False)
    _metrics: Optional[list[dict[str, Any]]] = field(default=None, repr=False)

    @property
    def coco(self) -> dict[str, Any]:
        if self._coco is None:
            self._coco = load_coco(self.coco_path, strict=False)
        return self._coco

    @property
    def metrics(self) -> list[dict[str, Any]]:
        if self._metrics is None:
            self._metrics = load_metrics(self.metrics_path) if self.metrics_path else []
        return self._metrics


def load_metrics(path: Path | str) -> list[dict[str, Any]]:
    """Read ``metrics.jsonl``; malformed lines are skipped with a warning."""
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"metrics file not found: {p}")
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("%s line %d is not valid JSON; skipped", p, n)
    return rows


# =========================================================================== helpers
def _stats(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "min": None, "p05": None, "median": None, "mean": None, "p95": None, "max": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": round(float(a.min()), 2),
        "p05": round(float(np.percentile(a, 5)), 2),
        "median": round(float(np.median(a)), 2),
        "mean": round(float(a.mean()), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "max": round(float(a.max()), 2),
    }


def bbox_area_records(coco: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-annotation box area (``w*h`` of the bbox) and area relative to its image."""
    images = {im["id"]: im for im in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    out = []
    for a in coco["annotations"]:
        im = images.get(a["image_id"])
        try:
            _, _, w, h = a["bbox"]
        except (KeyError, ValueError, TypeError):
            continue
        area = max(float(w), 0.0) * max(float(h), 0.0)
        img_area = im["width"] * im["height"] if im else float("nan")
        out.append(
            {
                "annotation_id": a["id"],
                "image_id": a["image_id"],
                "file_name": im["file_name"] if im else None,
                "category": cats.get(a["category_id"], f"unknown({a['category_id']})"),
                "bbox": a["bbox"],
                "box_area_px": round(area, 2),
                "rel_area": area / img_area if img_area else float("nan"),
                "min_side_px": round(min(float(w), float(h)), 2),
            }
        )
    return out


# =========================================================================== tools
def parse_coco_annotations(ctx: AuditContext) -> dict[str, Any]:
    """Re-parse the COCO file from disk, validate the schema, and report top-level counts."""
    data = json.loads(Path(ctx.coco_path).read_text(encoding="utf-8"))
    rep = validate_coco(data)
    ctx._coco = data if rep.ok else ctx._coco or data
    ann_per_image = Counter(a["image_id"] for a in data.get("annotations", []))
    n_img = len(data.get("images", []))
    return {
        "file": str(ctx.coco_path),
        "schema_valid": rep.ok,
        "schema_errors": rep.errors[:10],
        "schema_warnings": rep.warnings[:10],
        "n_images": n_img,
        "n_annotations": len(data.get("annotations", [])),
        "n_categories": len(data.get("categories", [])),
        "categories": [c["name"] for c in data.get("categories", [])],
        "images_without_annotations": sum(1 for im in data.get("images", []) if ann_per_image[im["id"]] == 0),
        "mean_annotations_per_image": round(len(data.get("annotations", [])) / n_img, 3) if n_img else 0.0,
        "image_sizes": _stats([im["width"] * im["height"] for im in data.get("images", [])]),
    }


def compute_bbox_area_stats(ctx: AuditContext, category: Optional[str] = None) -> dict[str, Any]:
    """Box-area statistics (pixels and fraction of image), overall and per category."""
    recs = bbox_area_records(ctx.coco)
    if category:
        recs = [r for r in recs if r["category"].lower() == category.lower()]
        if not recs:
            return {
                "error": f"no annotations for category '{category}'",
                "available": [c["name"] for c in ctx.coco["categories"]],
            }
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_cat[r["category"]].append(r)
    return {
        "scope": category or "all categories",
        "n_annotations": len(recs),
        "box_area_px": _stats([r["box_area_px"] for r in recs]),
        "rel_area": _stats([r["rel_area"] * 100 for r in recs]) | {"unit": "% of image area"},
        "per_category": {
            c: {
                "box_area_px": _stats([r["box_area_px"] for r in rs]),
                "rel_area_percent": _stats([r["rel_area"] * 100 for r in rs]),
            }
            for c, rs in sorted(by_cat.items())
        },
    }


def find_small_boxes(
    ctx: AuditContext,
    min_rel_area: float = 0.002,
    min_side_px: float = 8.0,
    min_area_px: float = 0.0,
    max_examples: int = 10,
) -> dict[str, Any]:
    """Flag suspiciously small boxes.

    A box is flagged if its area is below ``min_rel_area`` of the image, OR its shorter
    side is below ``min_side_px``, OR its area is below ``min_area_px`` (when > 0). It is also
    reported if it is a robust outlier within its class (modified z-score of log-area < -3.5).
    """
    recs = bbox_area_records(ctx.coco)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_cat[r["category"]].append(r)
    z_flag: set[int] = set()
    for rs in by_cat.values():
        la = np.log(np.maximum([r["box_area_px"] for r in rs], 1e-6))
        med = np.median(la)
        mad = np.median(np.abs(la - med))
        if mad > 0 and len(rs) >= 8:
            for r, v in zip(rs, 0.6745 * (la - med) / mad):
                if v < -3.5:
                    z_flag.add(r["annotation_id"])
    flagged = []
    for r in recs:
        reasons = []
        if r["rel_area"] < min_rel_area:
            reasons.append(f"rel_area {r['rel_area']:.5f} < {min_rel_area}")
        if r["min_side_px"] < min_side_px:
            reasons.append(f"min_side {r['min_side_px']}px < {min_side_px}px")
        if min_area_px > 0 and r["box_area_px"] < min_area_px:
            reasons.append(f"area {r['box_area_px']}px² < {min_area_px}px²")
        if r["annotation_id"] in z_flag:
            reasons.append("robust within-class outlier (modified z < -3.5)")
        if reasons:
            flagged.append({**r, "reasons": reasons})
    flagged.sort(key=lambda r: r["box_area_px"])
    per_cat = Counter(r["category"] for r in flagged)
    return {
        "criteria": {"min_rel_area": min_rel_area, "min_side_px": min_side_px, "min_area_px": min_area_px},
        "n_annotations": len(recs),
        "n_flagged": len(flagged),
        "fraction_flagged": round(len(flagged) / len(recs), 4) if recs else 0.0,
        "flagged_per_category": dict(per_cat),
        "smallest_examples": [
            {
                k: r[k]
                for k in (
                    "annotation_id",
                    "image_id",
                    "file_name",
                    "category",
                    "bbox",
                    "box_area_px",
                    "rel_area",
                    "reasons",
                )
            }
            for r in flagged[: max(1, max_examples)]
        ],
    }


def analyze_class_imbalance(ctx: AuditContext) -> dict[str, Any]:
    """Class counts, shares, imbalance ratio and normalised entropy."""
    cats = {c["id"]: c["name"] for c in ctx.coco["categories"]}
    counts = Counter({n: 0 for n in cats.values()})
    images_with: dict[str, set[int]] = defaultdict(set)
    for a in ctx.coco["annotations"]:
        name = cats.get(a["category_id"], f"unknown({a['category_id']})")
        counts[name] += 1
        images_with[name].add(a["image_id"])
    total = sum(counts.values())
    nonzero = [v for v in counts.values() if v > 0]
    ratio = (max(nonzero) / min(nonzero)) if nonzero else None
    probs = np.array([v / total for v in counts.values() if v > 0]) if total else np.array([])
    entropy = float(-(probs * np.log(probs)).sum() / math.log(len(counts))) if len(counts) > 1 and total else None
    severity = (
        "no annotations"
        if ratio is None
        else "severe"
        if ratio >= 10
        else "moderate"
        if ratio >= 3
        else "mild/balanced"
    )
    n_img = len(ctx.coco["images"])
    return {
        "total_annotations": total,
        "per_class": {
            n: {
                "count": c,
                "share_percent": round(100 * c / total, 2) if total else 0.0,
                "images_containing": len(images_with[n]),
                "image_coverage_percent": round(100 * len(images_with[n]) / n_img, 2) if n_img else 0.0,
            }
            for n, c in counts.most_common()
        },
        "imbalance_ratio_max_over_min": round(ratio, 3) if ratio else None,
        "normalized_entropy": round(entropy, 4) if entropy is not None else None,
        "classes_with_zero_annotations": [n for n, c in counts.items() if c == 0],
        "severity": severity,
        "severity_rule": "ratio >= 10 severe, >= 3 moderate, else mild/balanced",
    }


def check_annotation_integrity(ctx: AuditContext) -> dict[str, Any]:
    """Out-of-bounds boxes, degenerate shapes, duplicates and unannotated images."""
    images = {im["id"]: im for im in ctx.coco["images"]}
    oob, degenerate, dup = [], [], []
    seen: dict[tuple, int] = {}
    ann_per_image = Counter()
    for a in ctx.coco["annotations"]:
        ann_per_image[a["image_id"]] += 1
        im = images.get(a["image_id"])
        x, y, w, h = a["bbox"]
        if im and (x < -1 or y < -1 or x + w > im["width"] + 1 or y + h > im["height"] + 1):
            oob.append(a["id"])
        if w > 0 and h > 0 and max(w / h, h / w) > 20:
            degenerate.append(a["id"])
        key = (a["image_id"], a["category_id"], round(x), round(y), round(w), round(h))
        if key in seen:
            dup.append(a["id"])
        seen[key] = a["id"]
    empty = [i for i in images if ann_per_image[i] == 0]
    return {
        "n_out_of_bounds": len(oob),
        "out_of_bounds_ids": oob[:20],
        "n_extreme_aspect_ratio_gt20": len(degenerate),
        "extreme_aspect_ids": degenerate[:20],
        "n_duplicate_boxes": len(dup),
        "duplicate_ids": dup[:20],
        "n_images_without_annotations": len(empty),
        "image_ids_without_annotations": empty[:20],
    }


def analyze_training_metrics(ctx: AuditContext) -> dict[str, Any]:
    """Interpretable diagnostics on per-epoch metrics: best epoch, gap, overfitting, plateau, NaNs."""
    rows = ctx.metrics
    if not rows:
        return {"error": "no training metrics loaded"}

    def ok(v: Any) -> bool:
        return isinstance(v, (int, float)) and math.isfinite(v)

    val = [(r["epoch"], r["val_total"]) for r in rows if ok(r.get("val_total"))]
    tr_ = [(r["epoch"], r["train_total"]) for r in rows if ok(r.get("train_total"))]
    nonfinite = [
        r["epoch"]
        for r in rows
        if any(isinstance(v, float) and not math.isfinite(v) for v in r.values())
        or any(v is None for k, v in r.items() if k in ("train_total", "val_total"))
    ]
    findings: list[str] = []
    best_epoch, best_val = min(val, key=lambda t: t[1]) if val else (None, None)
    last = rows[-1]
    gap = (
        (last["val_total"] - last["train_total"]) if ok(last.get("val_total")) and ok(last.get("train_total")) else None
    )
    if nonfinite:
        findings.append(f"non-finite values in epochs {nonfinite}")
    n_ep = len(rows)
    if best_epoch is not None and n_ep >= 4 and best_epoch <= n_ep - 3 and last["val_total"] > best_val * 1.05:
        findings.append(
            f"validation loss has risen >5% since its best (epoch {best_epoch}) while training continued: "
            "possible overfitting"
        )
    if gap is not None and last["train_total"] > 0 and gap / last["train_total"] > 0.5:
        findings.append(
            f"final val loss exceeds train loss by {100 * gap / last['train_total']:.0f}%: generalisation gap"
        )
    if len(val) >= 5:
        recent = [v for _, v in val[-5:]]
        if (max(recent) - min(recent)) / max(abs(np.mean(recent)), 1e-9) < 0.01:
            findings.append("validation loss changed <1% over the last 5 epochs: plateau")
    if len(tr_) >= 2 and tr_[-1][1] >= tr_[0][1]:
        findings.append("training loss did not decrease from first to last epoch")
    maps = [(r["epoch"], r["val_map50"]) for r in rows if ok(r.get("val_map50"))]
    if maps and max(m for _, m in maps) < 0.1:
        findings.append(
            f"best val mAP@0.5 is only {max(m for _, m in maps):.3f}: detector has not learned useful localisation yet"
        )
    if n_ep < 5:
        findings.append(f"only {n_ep} epochs logged; trends are not reliable")
    return {
        "epochs_logged": n_ep,
        "best_val_loss": {"epoch": best_epoch, "value": round(best_val, 5) if best_val is not None else None},
        "first_epoch": {
            k: round(last_v, 5) if isinstance(last_v, float) else last_v
            for k, last_v in rows[0].items()
            if k in ("epoch", "train_total", "val_total", "val_map50")
        },
        "last_epoch": {
            k: round(v, 5) if isinstance(v, float) else v
            for k, v in last.items()
            if k in ("epoch", "lr", "train_total", "val_total", "val_map50", "val_map50_95", "train_grad_norm")
        },
        "best_val_map50": (
            {"epoch": max(maps, key=lambda t: t[1])[0], "value": round(max(m for _, m in maps), 5)} if maps else None
        ),
        "final_generalisation_gap_val_minus_train": round(gap, 5) if gap is not None else None,
        "findings": findings or ["no automatic warning triggered"],
    }


# =========================================================================== registry
def _clamp(v: Any, lo: float, hi: float, default: float) -> float:
    try:
        return min(max(float(v), lo), hi)
    except (TypeError, ValueError):
        return default


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "parse_coco_annotations": lambda ctx, **kw: parse_coco_annotations(ctx),
    "compute_bbox_area_stats": lambda ctx, **kw: compute_bbox_area_stats(ctx, kw.get("category")),
    "find_small_boxes": lambda ctx, **kw: find_small_boxes(
        ctx,
        _clamp(kw.get("min_rel_area"), 0, 1, 0.002),
        _clamp(kw.get("min_side_px"), 0, 10_000, 8.0),
        _clamp(kw.get("min_area_px"), 0, 1e9, 0.0),
        int(_clamp(kw.get("max_examples"), 1, 50, 10)),
    ),
    "analyze_class_imbalance": lambda ctx, **kw: analyze_class_imbalance(ctx),
    "check_annotation_integrity": lambda ctx, **kw: check_annotation_integrity(ctx),
    "analyze_training_metrics": lambda ctx, **kw: analyze_training_metrics(ctx),
}

_NO_ARGS = {"type": "object", "properties": {}}
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "parse_coco_annotations",
        "input_schema": _NO_ARGS,
        "description": "Parse the COCO JSON file from disk, validate its schema, and return "
        "image/annotation/category counts, "
        "images without annotations and image-size statistics. Use for questions about overall dataset size or "
        "validity.",
    },
    {
        "name": "compute_bbox_area_stats",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "Optional category name to restrict to (e.g. 'gripper')."}
            },
        },
        "description": "Compute bounding-box area statistics (min/p05/median/mean/p95/max) in pixels and as % "
        "of image area, overall and per category.",
    },
    {
        "name": "find_small_boxes",
        "input_schema": {
            "type": "object",
            "properties": {
                "min_rel_area": {
                    "type": "number",
                    "description": "Flag boxes covering less than this fraction of the image (default 0.002 = 0.2%).",
                },
                "min_side_px": {
                    "type": "number",
                    "description": "Flag boxes whose shorter side is below this many pixels (default 8).",
                },
                "min_area_px": {"type": "number", "description": "Optional absolute area threshold in px²."},
                "max_examples": {
                    "type": "integer",
                    "description": "How many of the smallest flagged boxes to list (default 10).",
                },
            },
        },
        "description": "Identify suspiciously small bounding boxes by relative area, minimum side length and "
        "within-class robust outlier test. Returns counts, per-category breakdown and the smallest examples.",
    },
    {
        "name": "analyze_class_imbalance",
        "input_schema": _NO_ARGS,
        "description": "Count annotations per class and report share, image coverage, max/min imbalance ratio, "
        "normalised entropy and a severity label.",
    },
    {
        "name": "check_annotation_integrity",
        "input_schema": _NO_ARGS,
        "description": "Find out-of-bounds boxes, extreme aspect ratios, duplicate boxes and images with no "
        "annotations.",
    },
    {
        "name": "analyze_training_metrics",
        "input_schema": _NO_ARGS,
        "description": "Analyse the per-epoch training log: best epoch, final train/val gap, overfitting, "
        "plateau, NaNs, mAP trend.",
    },
]


def execute_tool(name: str, args: dict[str, Any], ctx: AuditContext) -> dict[str, Any]:
    """Run a registered tool. Unknown names and tool failures become ``{"error": ...}`` results."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"unknown tool '{name}'", "available": sorted(TOOLS)}
    try:
        return fn(ctx, **(args or {}))
    except Exception as exc:  # tool failures are reported to the LLM, not raised
        logger.exception("tool %s failed", name)
        return {"error": f"{type(exc).__name__}: {exc}"}
