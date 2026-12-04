"""Shared synthetic-data helpers for tests (deterministic, offline)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from coco_utils import CocoBuilder

CLASSES = ["robot arm", "gripper", "robot base"]


def make_coco_dir(root: Path, n_images: int = 12, size: tuple[int, int] = (320, 240), seed: int = 0) -> Path:
    """Write images with rectangles of known geometry + a valid COCO file. Returns COCO path."""
    rng = np.random.default_rng(seed)
    w, h = size
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    b = CocoBuilder(CLASSES, "unit-test data")
    for k in range(n_images):
        img = np.full((h, w, 3), 60, np.uint8)
        name = f"img_{k:03d}.jpg"
        iid = b.add_image(name, w, h)
        for cname in CLASSES[: 1 + (k % 3)]:
            bw, bh = int(rng.integers(40, 100)), int(rng.integers(30, 80))
            x, y = int(rng.integers(5, w - bw - 5)), int(rng.integers(5, h - bh - 5))
            cv2.rectangle(img, (x, y), (x + bw - 1, y + bh - 1), (200, 120, 40), -1)
            poly = [float(v) for v in (x, y, x + bw, y, x + bw, y + bh, x, y + bh)]
            b.add_annotation(iid, b.category_id(cname), (x, y, bw, bh), segmentation=[poly])
        cv2.imwrite(str(img_dir / name), img)
    path = root / "annotations.json"
    b.save(path, image_root=img_dir, check_images=True)
    return path
