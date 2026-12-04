"""COCO dataset, OpenCV preprocessing and geometry-consistent augmentation.

Design
------
* Every annotation is reduced to polygons (its segmentation, or the four box
  corners when it has none). A transform is a 3x3 homogeneous matrix applied
  to polygon vertices; the box is then re-derived from the transformed
  polygon. Boxes and masks therefore cannot drift apart.
* Resize (letterbox) and random affine are composed into ONE matrix so the
  image is interpolated exactly once.
* COCO coordinates are continuous (pixel ``i`` covers ``[i, i+1)``) while
  ``cv2.warpAffine`` works in pixel-index space (centre of pixel ``i`` is at
  ``i``). ``to_cv2_matrix`` converts between the two; skipping it causes a
  systematic half-pixel error under scaling.
* Augmentation randomness is derived from ``(seed, epoch, index)`` so a run
  is bit-reproducible regardless of the number of DataLoader workers.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from coco_utils import load_coco

logger = logging.getLogger(__name__)

PAD_VALUE = (114, 114, 114)


class DataError(RuntimeError):
    """Raised when an image or annotation cannot be used."""


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class PreprocessConfig:
    img_size: int = 256
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)  # RGB
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    rotate_deg: float = 15.0
    scale_range: tuple[float, float] = (0.75, 1.25)
    translate_frac: float = 0.10
    shear_deg: float = 5.0
    hflip_prob: float = 0.5
    brightness: float = 0.20
    contrast: float = 0.20
    saturation: float = 0.20
    min_visibility: float = 0.25  # fraction of a box that must stay inside the frame
    min_box_px: float = 2.0  # smallest allowed side after transform


# --------------------------------------------------------------------------- matrices
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def scaling(sx: float, sy: Optional[float] = None) -> np.ndarray:
    return np.array([[sx, 0, 0], [0, sx if sy is None else sy, 0], [0, 0, 1]], dtype=np.float64)


def rotation(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def shear_x(deg: float) -> np.ndarray:
    return np.array([[1, math.tan(math.radians(deg)), 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)


def hflip_matrix(width: float) -> np.ndarray:
    return np.array([[-1, 0, width], [0, 1, 0], [0, 0, 1]], dtype=np.float64)


def letterbox_matrix(src_w: int, src_h: int, size: int) -> np.ndarray:
    """Aspect-preserving resize + centre pad to a ``size`` x ``size`` canvas."""
    s = min(size / src_w, size / src_h)
    return translation((size - src_w * s) / 2.0, (size - src_h * s) / 2.0) @ scaling(s)


def random_affine_matrix(rng: np.random.Generator, w: int, h: int, cfg: PreprocessConfig) -> np.ndarray:
    """Random rotation/scale/shear/translation/flip about the image centre (continuous coords)."""
    cx, cy = w / 2.0, h / 2.0
    angle = rng.uniform(-cfg.rotate_deg, cfg.rotate_deg)
    scale = rng.uniform(*cfg.scale_range)
    shear = rng.uniform(-cfg.shear_deg, cfg.shear_deg)
    tx = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * w
    ty = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * h
    m = translation(cx + tx, cy + ty) @ rotation(angle) @ shear_x(shear) @ scaling(scale) @ translation(-cx, -cy)
    if rng.random() < cfg.hflip_prob:
        m = m @ hflip_matrix(w)
    return m


def to_cv2_matrix(m_continuous: np.ndarray) -> np.ndarray:
    """Conjugate a continuous-coordinate matrix into cv2 pixel-index space."""
    return translation(-0.5, -0.5) @ m_continuous @ translation(0.5, 0.5)


def transform_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 matrix to an ``(N, 2)`` array of (x, y) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    homog = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    out = homog @ m.T
    return out[:, :2] / out[:, 2:3]


# --------------------------------------------------------------------------- annotations
def annotation_polygons(ann: dict[str, Any]) -> list[np.ndarray]:
    """Polygons for an annotation: its segmentation or, failing that, its box corners."""
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg:
        polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in seg if len(p) >= 6]
        if polys:
            return polys
    x, y, w, h = ann["bbox"]
    return [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)]


def transform_annotations(
    polygons: Sequence[Sequence[np.ndarray]],
    m: np.ndarray,
    out_w: int,
    out_h: int,
    min_visibility: float,
    min_box_px: float,
) -> tuple[np.ndarray, np.ndarray, list[list[np.ndarray]]]:
    """Transform annotation polygons and derive clipped boxes.

    Returns:
        boxes: ``(K, 4)`` float32 xyxy in output pixels, clipped to the canvas.
        keep: ``(len(polygons),)`` bool -- which input annotations survived.
        polys: transformed polygons for the survivors (unclipped).
    """
    boxes, keep, kept_polys = [], np.zeros(len(polygons), dtype=bool), []
    for i, group in enumerate(polygons):
        tp = [transform_points(m, p) for p in group]
        allp = np.concatenate(tp, axis=0)
        x1, y1 = allp.min(axis=0)
        x2, y2 = allp.max(axis=0)
        full = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
        cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, out_w), min(y2, out_h)
        cw, ch = cx2 - cx1, cy2 - cy1
        if full <= 0 or cw < min_box_px or ch < min_box_px or (cw * ch) / full < min_visibility:
            continue
        keep[i] = True
        boxes.append([cx1, cy1, cx2, cy2])
        kept_polys.append(tp)
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), keep, kept_polys


def rasterize_masks(polys: Sequence[Sequence[np.ndarray]], out_h: int, out_w: int) -> np.ndarray:
    """Rasterise polygon groups to a ``(N, H, W)`` uint8 mask stack.

    ``fillPoly`` takes pixel-index coordinates, so a half pixel is subtracted
    from the continuous polygon vertices.
    """
    masks = np.zeros((len(polys), out_h, out_w), dtype=np.uint8)
    for i, group in enumerate(polys):
        cv_polys = [np.round(p - 0.5).astype(np.int32) for p in group]
        cv2.fillPoly(masks[i], cv_polys, 1)
    return masks


# --------------------------------------------------------------------------- image ops
def read_image(path: Path | str) -> np.ndarray:
    """Read a BGR uint8 image (EXIF orientation applied by OpenCV).

    The annotator uses this same function, so stored widths/heights and
    coordinates always refer to the same pixel grid.
    """
    arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if arr is None or arr.size == 0:
        raise DataError(f"cannot decode image: {path}")
    if arr.ndim != 3 or min(arr.shape[:2]) < 2:
        raise DataError(f"invalid image dimensions {arr.shape} for {path}")
    return arr


def photometric_jitter(img_bgr: np.ndarray, rng: np.random.Generator, cfg: PreprocessConfig) -> np.ndarray:
    """Brightness / contrast / saturation jitter. Geometry-neutral."""
    alpha = 1.0 + rng.uniform(-cfg.contrast, cfg.contrast)
    beta = rng.uniform(-cfg.brightness, cfg.brightness) * 255.0
    out = cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 1.0 + rng.uniform(-cfg.saturation, cfg.saturation)
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def warp_image(img_bgr: np.ndarray, m_continuous: np.ndarray, out_size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if m_continuous[0, 0] ** 2 + m_continuous[1, 0] ** 2 < 1.0 else cv2.INTER_LINEAR
    return cv2.warpAffine(
        img_bgr,
        to_cv2_matrix(m_continuous)[:2],
        (out_size, out_size),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=PAD_VALUE,
    )


def normalize_image(img_bgr: np.ndarray, cfg: PreprocessConfig) -> torch.Tensor:
    """BGR uint8 HWC -> normalised RGB float32 CHW tensor."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.asarray(cfg.mean, dtype=np.float32)) / np.asarray(cfg.std, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))


def denormalize_image(t: torch.Tensor, cfg: PreprocessConfig) -> np.ndarray:
    """Inverse of :func:`normalize_image`; returns RGB uint8 HWC."""
    arr = t.detach().cpu().numpy().transpose(1, 2, 0) * np.asarray(cfg.std) + np.asarray(cfg.mean)
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def draw_boxes(
    rgb: np.ndarray,
    boxes: np.ndarray,
    labels: Sequence[int],
    names: Sequence[str],
    scores: Optional[Sequence[float]] = None,
    color: tuple[int, int, int] = (0, 200, 90),
) -> np.ndarray:
    """Draw xyxy boxes on an RGB image (returns a copy)."""
    out = np.ascontiguousarray(rgb).copy()
    for i, b in enumerate(np.asarray(boxes).reshape(-1, 4)):
        p1, p2 = (int(round(b[0])), int(round(b[1]))), (int(round(b[2])), int(round(b[3])))
        cv2.rectangle(out, p1, p2, color, 1)
        txt = names[int(labels[i])] + (f" {scores[i]:.2f}" if scores is not None else "")
        cv2.putText(out, txt, (p1[0], max(p1[1] - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- COCO index
class CocoIndex:
    """Parsed, validated and file-checked view of a COCO annotation file."""

    def __init__(self, coco_path: Path | str, image_root: Path | str, verify_images: bool = True) -> None:
        self.image_root = Path(image_root)
        data = load_coco(coco_path, strict=True)  # schema errors abort here
        self.categories = sorted(data["categories"], key=lambda c: c["id"])
        self.cat_ids = [c["id"] for c in self.categories]
        self.cat_names = [c["name"] for c in self.categories]
        self._cat_to_idx = {cid: i for i, cid in enumerate(self.cat_ids)}
        self.images = {im["id"]: im for im in data["images"]}
        self.anns: dict[int, list[dict[str, Any]]] = {i: [] for i in self.images}
        skipped_crowd = 0
        for a in data["annotations"]:
            if a.get("iscrowd", 0):
                skipped_crowd += 1
                continue
            self.anns[a["image_id"]].append(a)
        if skipped_crowd:
            logger.warning("Skipped %d crowd annotations (RLE masks unsupported)", skipped_crowd)

        self.dropped: dict[int, str] = {}
        for iid, im in self.images.items():
            reason = self._check_file(im, verify_images)
            if reason:
                self.dropped[iid] = reason
                logger.warning("Dropping image %s (%s): %s", iid, im["file_name"], reason)
        self.valid_ids = [i for i in sorted(self.images) if i not in self.dropped]
        if not self.valid_ids:
            raise DataError("no usable images after validation")

    def _check_file(self, im: dict[str, Any], verify: bool) -> Optional[str]:
        p = self.image_root / im["file_name"]
        if not p.is_file():
            return "file missing"
        if not verify:
            return None
        try:
            arr = read_image(p)
        except DataError as exc:
            return str(exc)
        if arr.shape[:2] != (im["height"], im["width"]):
            return f"size mismatch: json {im['width']}x{im['height']} vs file {arr.shape[1]}x{arr.shape[0]}"
        return None

    def class_index(self, category_id: int) -> int:
        return self._cat_to_idx[category_id]


def split_image_ids(ids: Sequence[int], val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Deterministic train/val split by image id."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    ids = sorted(ids)
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_fraction)))
    if n_val >= len(ids):
        raise ValueError("not enough images to create a validation split")
    val = sorted(ids[i] for i in perm[:n_val])
    train = sorted(ids[i] for i in perm[n_val:])
    return train, val


# --------------------------------------------------------------------------- dataset
class CocoDetectionDataset(Dataset):
    """Yields letterboxed, optionally augmented, normalised samples from COCO."""

    def __init__(
        self,
        index: CocoIndex,
        image_ids: Sequence[int],
        cfg: PreprocessConfig = PreprocessConfig(),
        augment: bool = False,
        seed: int = 0,
        return_masks: bool = False,
    ) -> None:
        unknown = set(image_ids) - set(index.valid_ids)
        if unknown:
            raise DataError(f"image ids not usable: {sorted(unknown)[:5]}")
        self.index, self.ids, self.cfg = index, list(image_ids), cfg
        self.augment, self.seed, self.return_masks, self.epoch = augment, seed, return_masks, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict[str, Any]:
        iid = self.ids[i]
        info = self.index.images[iid]
        img = read_image(self.index.image_root / info["file_name"])
        h, w = img.shape[:2]

        anns = self.index.anns[iid]
        polygons = [annotation_polygons(a) for a in anns]
        labels = np.array([self.index.class_index(a["category_id"]) for a in anns], dtype=np.int64)

        m = letterbox_matrix(w, h, self.cfg.img_size)
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            m = m @ random_affine_matrix(rng, w, h, self.cfg)
            img = photometric_jitter(img, rng, self.cfg)
        out = warp_image(img, m, self.cfg.img_size)

        boxes, keep, polys = transform_annotations(
            polygons, m, self.cfg.img_size, self.cfg.img_size, self.cfg.min_visibility, self.cfg.min_box_px
        )
        sample: dict[str, Any] = {
            "image": normalize_image(out, self.cfg),
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels[keep]),
            "image_id": iid,
            "orig_size": (h, w),
        }
        if self.return_masks:
            sample["masks"] = torch.from_numpy(rasterize_masks(polys, self.cfg.img_size, self.cfg.img_size))
        return sample


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack images; keep variable-length targets as lists."""
    out: dict[str, Any] = {"image": torch.stack([b["image"] for b in batch])}
    for key in ("boxes", "labels", "image_id", "orig_size", "masks"):
        if key in batch[0]:
            out[key] = [b[key] for b in batch]
    return out


def _worker_init(worker_id: int) -> None:
    cv2.setNumThreads(0)  # avoid CPU oversubscription with multiple workers


def build_dataloaders(
    coco_path: Path | str,
    image_root: Path | str,
    cfg: PreprocessConfig = PreprocessConfig(),
    batch_size: int = 8,
    val_fraction: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    verify_images: bool = True,
) -> tuple[DataLoader, DataLoader, CocoIndex]:
    """Build train (augmented, shuffled) and val (clean) loaders."""
    index = CocoIndex(coco_path, image_root, verify_images=verify_images)
    train_ids, val_ids = split_image_ids(index.valid_ids, val_fraction, seed)
    train_ds = CocoDetectionDataset(index, train_ids, cfg, augment=True, seed=seed)
    val_ds = CocoDetectionDataset(index, val_ids, cfg, augment=False, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    kw = dict(collate_fn=collate_fn, num_workers=num_workers, worker_init_fn=_worker_init)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False, **kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **kw)
    logger.info("Dataset: %d train / %d val images, classes=%s", len(train_ds), len(val_ds), index.cat_names)
    return train_loader, val_loader, index
