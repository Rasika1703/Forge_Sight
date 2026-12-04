"""COCO JSON schema validation, construction and loading.

This module is shared by every phase: the annotator writes through
:class:`CocoBuilder`, the dataset and the auditor read through
:func:`load_coco`. Validation is hand written (no jsonschema dependency) so
that semantic rules -- referential integrity, bbox/polygon geometry, area
consistency -- are checked as well as key presence.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

AREA_REL_TOL = 0.05  # allowed |area - expected| / expected for box-only annotations
BBOX_EDGE_TOL = 1.0  # pixels a bbox may exceed the image before it is an error


class CocoValidationError(ValueError):
    """Raised when a COCO document violates the schema."""

    def __init__(self, report: "ValidationReport") -> None:
        self.report = report
        head = "; ".join(report.errors[:5])
        more = f" (+{len(report.errors) - 5} more)" if len(report.errors) > 5 else ""
        super().__init__(f"{len(report.errors)} COCO validation error(s): {head}{more}")


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings}


# --------------------------------------------------------------------------- geometry
def xywh_to_xyxy(b: Iterable[float]) -> tuple[float, float, float, float]:
    x, y, w, h = b
    return (x, y, x + w, y + h)


def xyxy_to_xywh(b: Iterable[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = b
    return (x1, y1, x2 - x1, y2 - y1)


def polygon_area(flat: list[float]) -> float:
    """Shoelace area of a flat COCO polygon ``[x1, y1, x2, y2, ...]``."""
    pts = np.asarray(flat, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# --------------------------------------------------------------------------- validation
def validate_coco(
    data: dict[str, Any],
    image_root: Optional[Path] = None,
    check_images: bool = False,
) -> ValidationReport:
    """Validate a COCO detection/segmentation document.

    Args:
        data: Parsed JSON.
        image_root: If given with ``check_images``, every ``file_name`` must
            exist beneath it and decode with the stored width/height.
        check_images: Decode every image (slow, but catches corrupt files).
    """
    rep = ValidationReport()
    err, warn = rep.errors.append, rep.warnings.append

    if not isinstance(data, dict):
        err("top level must be an object")
        return rep
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list):
            err(f"missing or non-list top-level key '{key}'")
    if rep.errors:
        return rep

    # categories
    cat_ids: set[int] = set()
    cat_names: set[str] = set()
    for i, c in enumerate(data["categories"]):
        if not isinstance(c, dict) or not isinstance(c.get("id"), int) or not isinstance(c.get("name"), str):
            err(f"categories[{i}] needs int 'id' and str 'name'")
            continue
        if c["id"] in cat_ids:
            err(f"duplicate category id {c['id']}")
        if c["name"] in cat_names:
            err(f"duplicate category name '{c['name']}'")
        cat_ids.add(c["id"])
        cat_names.add(c["name"])
    if not data["categories"]:
        err("categories is empty")

    # images
    images: dict[int, dict[str, Any]] = {}
    for i, im in enumerate(data["images"]):
        if not isinstance(im, dict):
            err(f"images[{i}] is not an object")
            continue
        iid, fn, w, h = im.get("id"), im.get("file_name"), im.get("width"), im.get("height")
        if not isinstance(iid, int) or isinstance(iid, bool):
            err(f"images[{i}] missing int 'id'")
            continue
        if iid in images:
            err(f"duplicate image id {iid}")
        if not isinstance(fn, str) or not fn:
            err(f"image {iid}: missing 'file_name'")
        if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
            err(f"image {iid}: width/height must be positive ints (got {w!r}, {h!r})")
            continue
        images[iid] = im
        if check_images and image_root is not None and isinstance(fn, str):
            p = Path(image_root) / fn
            if not p.is_file():
                err(f"image {iid}: file not found: {p}")
            else:
                arr = cv2.imread(str(p))
                if arr is None:
                    err(f"image {iid}: cannot decode {p}")
                elif arr.shape[:2] != (h, w):
                    err(f"image {iid}: stored size {w}x{h} != actual {arr.shape[1]}x{arr.shape[0]}")

    # annotations
    ann_ids: set[int] = set()
    for i, a in enumerate(data["annotations"]):
        if not isinstance(a, dict):
            err(f"annotations[{i}] is not an object")
            continue
        aid = a.get("id")
        tag = f"annotation {aid if aid is not None else f'#{i}'}"
        if not isinstance(aid, int) or isinstance(aid, bool):
            err(f"annotations[{i}] missing int 'id'")
        elif aid in ann_ids:
            err(f"duplicate annotation id {aid}")
        else:
            ann_ids.add(aid)
        if a.get("image_id") not in images:
            err(f"{tag}: image_id {a.get('image_id')!r} does not reference an image")
            continue
        if a.get("category_id") not in cat_ids:
            err(f"{tag}: category_id {a.get('category_id')!r} does not reference a category")
        if a.get("iscrowd", 0) not in (0, 1):
            err(f"{tag}: iscrowd must be 0 or 1")
        im = images[a["image_id"]]
        bbox = a.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(_is_num(v) for v in bbox)):
            err(f"{tag}: bbox must be 4 finite numbers [x, y, w, h]")
            continue
        x, y, bw, bh = bbox
        if bw <= 0 or bh <= 0:
            err(f"{tag}: bbox has non-positive size ({bw}, {bh})")
            continue
        if (
            x < -BBOX_EDGE_TOL
            or y < -BBOX_EDGE_TOL
            or x + bw > im["width"] + BBOX_EDGE_TOL
            or y + bh > im["height"] + BBOX_EDGE_TOL
        ):
            err(f"{tag}: bbox {bbox} exceeds image {im['width']}x{im['height']}")
        if not _is_num(a.get("area")) or a["area"] <= 0:
            err(f"{tag}: area must be a positive number")
        seg = a.get("segmentation")
        if seg:
            if isinstance(seg, list):
                for pi, poly in enumerate(seg):
                    if not (
                        isinstance(poly, list)
                        and len(poly) >= 6
                        and len(poly) % 2 == 0
                        and all(_is_num(v) for v in poly)
                    ):
                        err(f"{tag}: segmentation[{pi}] needs an even number (>=6) of finite coords")
            elif not isinstance(seg, dict):
                err(f"{tag}: segmentation must be polygon list or RLE dict")
        elif _is_num(a.get("area")) and abs(a["area"] - bw * bh) > AREA_REL_TOL * bw * bh:
            warn(f"{tag}: area {a['area']:.1f} differs from bbox w*h {bw * bh:.1f}")
    return rep


def load_coco(
    path: Path | str, image_root: Optional[Path] = None, check_images: bool = False, strict: bool = True
) -> dict[str, Any]:
    """Load and validate a COCO JSON file.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        CocoValidationError: if ``strict`` and the document is invalid.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"COCO file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    rep = validate_coco(data, image_root=image_root, check_images=check_images)
    for w in rep.warnings:
        logger.warning("COCO warning: %s", w)
    if strict and not rep.ok:
        raise CocoValidationError(rep)
    return data


# --------------------------------------------------------------------------- builder
class CocoBuilder:
    """Incrementally assemble a COCO document and validate it on save."""

    def __init__(self, category_names: list[str], description: str, licenses: Optional[list[dict]] = None) -> None:
        self.categories = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(category_names)]
        self.images: list[dict[str, Any]] = []
        self.annotations: list[dict[str, Any]] = []
        self.licenses = licenses or [{"id": 1, "name": "per-image (see image 'license' field)", "url": ""}]
        self.info = {
            "description": description,
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._name_to_id = {c["name"]: c["id"] for c in self.categories}

    def category_id(self, name: str) -> int:
        return self._name_to_id[name]

    def add_image(self, file_name: str, width: int, height: int, **extra: Any) -> int:
        image_id = len(self.images) + 1
        self.images.append(
            {"id": image_id, "file_name": file_name, "width": int(width), "height": int(height), **extra}
        )
        return image_id

    def add_annotation(
        self,
        image_id: int,
        category_id: int,
        bbox_xywh: Iterable[float],
        segmentation: Optional[list[list[float]]] = None,
        area: Optional[float] = None,
        **extra: Any,
    ) -> int:
        bbox = [round(float(v), 2) for v in bbox_xywh]
        if area is None:
            area = polygon_area(segmentation[0]) if segmentation else bbox[2] * bbox[3]
        ann_id = len(self.annotations) + 1
        self.annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": category_id,
                "bbox": bbox,
                "area": round(float(area), 2),
                "segmentation": segmentation or [],
                "iscrowd": 0,
                **extra,
            }
        )
        return ann_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "info": self.info,
            "licenses": self.licenses,
            "images": self.images,
            "annotations": self.annotations,
            "categories": self.categories,
        }

    def save(self, path: Path | str, image_root: Optional[Path] = None, check_images: bool = False) -> ValidationReport:
        """Validate then write. Refuses to write an invalid document."""
        doc = self.to_dict()
        rep = validate_coco(doc, image_root=image_root, check_images=check_images)
        if not rep.ok:
            raise CocoValidationError(rep)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        logger.info("Wrote %d images / %d annotations to %s", len(self.images), len(self.annotations), path)
        return rep
