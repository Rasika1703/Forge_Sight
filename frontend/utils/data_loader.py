"""Dataset access layer for ForgeSight.

Everything here reads real files produced by the backend pipeline
(``coco_utils.py`` / the regenerated ``data_synth`` dataset). Nothing is
invented: if a file is missing, functions return ``None`` / empty structures
and the calling page is expected to show an honest "not available" message.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from utils import paths


@dataclass
class DatasetSummary:
    coco_path: str
    images_dir: str
    n_images: int
    n_annotations: int
    n_categories: int
    categories: list[str]
    images_without_annotations: int
    mean_annotations_per_image: float
    format_name: str = "COCO (instance segmentation + bbox)"


def _load_coco_raw() -> Optional[dict[str, Any]]:
    cp = paths.coco_path()
    if cp is None:
        return None
    try:
        from coco_utils import load_coco  # backend module
        return load_coco(cp)
    except Exception:
        import json
        try:
            return json.loads(cp.read_text())
        except Exception:
            return None


@lru_cache(maxsize=1)
def load_coco() -> Optional[dict[str, Any]]:
    return _load_coco_raw()


def get_dataset_summary() -> Optional[DatasetSummary]:
    coco = load_coco()
    if coco is None:
        return None
    images = coco.get("images", [])
    anns = coco.get("annotations", [])
    cats = coco.get("categories", [])
    cat_names = [c["name"] for c in cats]
    img_ids_with_ann = {a["image_id"] for a in anns}
    missing = sum(1 for im in images if im["id"] not in img_ids_with_ann)
    mean_ann = round(len(anns) / len(images), 3) if images else 0.0
    return DatasetSummary(
        coco_path=str(paths.coco_path()),
        images_dir=str(paths.images_dir()) if paths.images_dir() else "",
        n_images=len(images),
        n_annotations=len(anns),
        n_categories=len(cats),
        categories=cat_names,
        images_without_annotations=missing,
        mean_annotations_per_image=mean_ann,
    )


def list_images(limit: Optional[int] = None) -> list[dict[str, Any]]:
    coco = load_coco()
    if coco is None:
        return []
    images = coco.get("images", [])
    return images[:limit] if limit else images


def annotations_for_image(image_id: int) -> list[dict[str, Any]]:
    coco = load_coco()
    if coco is None:
        return []
    return [a for a in coco.get("annotations", []) if a["image_id"] == image_id]


def category_lookup() -> dict[int, str]:
    coco = load_coco()
    if coco is None:
        return {}
    return {c["id"]: c["name"] for c in coco.get("categories", [])}


def image_file_path(file_name: str) -> Optional[Path]:
    d = paths.images_dir()
    if d is None:
        return None
    p = d / file_name
    return p if p.exists() else None


def class_distribution() -> dict[str, int]:
    coco = load_coco()
    if coco is None:
        return {}
    cats = category_lookup()
    counts: dict[str, int] = {name: 0 for name in cats.values()}
    for a in coco.get("annotations", []):
        name = cats.get(a["category_id"])
        if name:
            counts[name] = counts.get(name, 0) + 1
    return counts


def class_object_counts_by_image() -> dict[str, list[int]]:
    """Per-class object count per image, for imbalance / distribution analysis."""
    coco = load_coco()
    if coco is None:
        return {}
    cats = category_lookup()
    per_image: dict[int, dict[str, int]] = {}
    for a in coco.get("annotations", []):
        name = cats.get(a["category_id"])
        per_image.setdefault(a["image_id"], {}).setdefault(name, 0)
        per_image[a["image_id"]][name] += 1
    out: dict[str, list[int]] = {name: [] for name in cats.values()}
    for im in coco.get("images", []):
        counts = per_image.get(im["id"], {})
        for name in cats.values():
            out[name].append(counts.get(name, 0))
    return out
