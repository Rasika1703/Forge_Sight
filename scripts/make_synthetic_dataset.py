"""Generate a SYNTHETIC robot-arm dataset (OpenCV drawing) in COCO format.

Purpose: smoke-test Phases 2-3 end to end when the Playwright scrape / Grounding DINO weights are
unavailable (offline CI, sandbox). It is NOT a substitute for the real dataset: metrics trained on it
say nothing about real robot images. The COCO ``info.description`` states this explicitly.

    python scripts/make_synthetic_dataset.py --out data_synth --n 150 --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coco_utils import CocoBuilder  # noqa: E402

CLASSES = ["robot arm", "gripper", "robot base"]


def _rot_rect(cx: float, cy: float, length: float, width: float, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    local = np.array([[0, -width / 2], [length, -width / 2], [length, width / 2], [0, width / 2]])
    return local @ np.array([[c, s], [-s, c]]) + [cx, cy]


def render_scene(rng: np.random.Generator, w: int = 640, h: int = 480):
    """Returns image and a list of (class_name, polygon[N,2])."""
    top = rng.integers(120, 220, 3)
    img = (np.linspace(top, top * 0.6, h)[:, None, :] * np.ones((1, w, 1))).astype(np.uint8)
    img = np.clip(img.astype(np.int16) + rng.integers(-12, 12, img.shape), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, int(h * 0.88)), (w, h), tuple(int(v) for v in rng.integers(40, 90, 3)), -1)

    color = tuple(int(v) for v in rng.integers(30, 255, 3))
    dark = tuple(int(v * 0.55) for v in color)
    bw, bh = rng.integers(90, 160), rng.integers(50, 90)
    bx = int(rng.integers(40, w - bw - 40))
    by = int(h * 0.88) - bh
    base = np.array([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], float)
    cv2.fillPoly(img, [base.astype(np.int32)], dark)

    objs = [("robot base", base)]
    px, py = bx + bw / 2, by
    angle = -np.pi / 2 + rng.uniform(-0.9, 0.9)
    link_polys = []
    for length, width in ((rng.uniform(110, 170), 26), (rng.uniform(90, 140), 20)):
        poly = _rot_rect(px, py, length, width, angle)
        cv2.fillPoly(img, [poly.astype(np.int32)], color)
        cv2.circle(img, (int(px), int(py)), 14, dark, -1)
        link_polys.append(poly)
        px, py = px + length * np.cos(angle), py + length * np.sin(angle)
        angle += rng.uniform(-1.2, 1.2)
    arm_pts = np.concatenate(link_polys)
    objs.append(("robot arm", cv2.convexHull(arm_pts.astype(np.float32)).reshape(-1, 2).astype(float)))

    if rng.random() < 0.75:  # gripper not always visible -> natural class imbalance
        fingers = []
        for sgn in (-1, 1):
            off = _rot_rect(px, py, rng.uniform(22, 34), 7, angle + sgn * 0.35)
            cv2.fillPoly(img, [off.astype(np.int32)], dark)
            fingers.append(off)
        objs.append(
            ("gripper", cv2.convexHull(np.concatenate(fingers).astype(np.float32)).reshape(-1, 2).astype(float))
        )
    return img, objs


def scene_is_usable(objs, w: int, h: int, min_side: float = 8.0, min_visible: float = 0.9) -> bool:
    """Reject scenes where an object is (mostly) off-canvas, so clipped boxes stay well-formed."""
    for _, poly in objs:
        full = poly.max(0) - poly.min(0)
        clipped = np.clip(poly, 0, [w, h])
        c = clipped.max(0) - clipped.min(0)
        if c.min() < min_side or (c[0] * c[1]) < min_visible * (full[0] * full[1]):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data_synth"))
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    img_dir = a.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    b = CocoBuilder(CLASSES, "SYNTHETIC smoke-test dataset drawn with OpenCV (not real robot images).")
    for k in range(a.n):
        img, objs = render_scene(rng)
        while not scene_is_usable(objs, img.shape[1], img.shape[0]):
            img, objs = render_scene(rng)
        h, w = img.shape[:2]
        name = f"synth_{k + 1:04d}.jpg"
        cv2.imwrite(str(img_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        iid = b.add_image(name, w, h, license="synthetic")
        for cname, poly in objs:
            poly = np.clip(poly, 0, [w, h])
            x1, y1 = poly.min(0)
            x2, y2 = poly.max(0)
            b.add_annotation(
                iid, b.category_id(cname), (x1, y1, x2 - x1, y2 - y1), segmentation=[poly.ravel().round(2).tolist()]
            )
    b.save(a.out / "annotations.json", image_root=img_dir, check_images=True)
    print(f"wrote {len(b.images)} images / {len(b.annotations)} annotations to {a.out}")


if __name__ == "__main__":
    main()
