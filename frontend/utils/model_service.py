"""Wraps the real trained model (``train.py``'s ``DetectorNet`` +
``detection.py``'s ``postprocess``) for interactive inference in the
Vision Inspection Studio page.

This module is written defensively: PyTorch and a trained checkpoint are
both optional in any given environment. If either is missing, functions
return a structured "unavailable" status instead of raising, and the page
tells the user exactly what to install / run to enable live inference.
Nothing here ever returns a fabricated detection.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from utils import paths, metrics_service


@dataclass
class ModelStatus:
    torch_available: bool
    checkpoint_found: bool
    checkpoint_path: Optional[str]
    class_names: list[str] = field(default_factory=list)
    device: str = "cpu"
    error: Optional[str] = None


def get_status() -> ModelStatus:
    try:
        import torch  # noqa: F401
        torch_ok = True
    except Exception as e:
        return ModelStatus(torch_available=False, checkpoint_found=False,
                            checkpoint_path=None, error=f"PyTorch not installed: {e}")

    run = metrics_service.latest_run()
    ckpt = metrics_service.best_checkpoint_path(run) if run else None
    class_names = []
    if run and run.summary:
        class_names = run.summary.get("class_names", [])

    return ModelStatus(
        torch_available=torch_ok,
        checkpoint_found=ckpt is not None,
        checkpoint_path=str(ckpt) if ckpt else None,
        class_names=class_names,
    )


_MODEL_CACHE: dict[str, Any] = {}


def _load_model(ckpt_path: Path, base_channels: int, num_classes: int):
    import torch
    from train import DetectorNet

    key = str(ckpt_path)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    model = DetectorNet(num_classes=num_classes, base_channels=base_channels)
    state = torch.load(ckpt_path, map_location="cpu")
    sd = state.get("model", state.get("model_state_dict", state))
    model.load_state_dict(sd)
    model.eval()
    _MODEL_CACHE[key] = model
    return model


def run_inference(image_bgr: np.ndarray, score_thr: float = 0.3) -> dict[str, Any]:
    """Runs the real trained model on an image. Returns a dict with keys:
    ok, message, detections (list of {class_name, score, bbox_xyxy}),
    inference_time_s, img_size.
    """
    status = get_status()
    if not status.torch_available:
        return {"ok": False, "message": "PyTorch is not installed in this environment, "
                                         "so live inference cannot run. Install requirements.txt.",
                "detections": []}
    if not status.checkpoint_found:
        return {"ok": False, "message": "No trained checkpoint was found under runs/<run>/best.pt "
                                         "or last.pt. Train a model on the Training Runs page first.",
                "detections": []}

    run = metrics_service.latest_run()
    cfg = (run.summary or {}).get("config", {}) if run else {}
    base_channels = cfg.get("base_channels", 32)
    class_names = status.class_names or ["robot arm", "gripper", "robot base"]
    img_size = cfg.get("img_size", 256)

    try:
        import torch
        from dataset import PreprocessConfig, letterbox_matrix, warp_image, normalize_image
        from detection import postprocess

        t0 = time.time()
        h, w = image_bgr.shape[:2]
        pcfg = PreprocessConfig(img_size=img_size)
        m = letterbox_matrix(w, h, img_size)
        warped = warp_image(image_bgr, m, img_size)
        norm = normalize_image(warped, pcfg)
        tensor = norm.unsqueeze(0).float()

        model = _load_model(Path(status.checkpoint_path), base_channels, len(class_names))
        with torch.no_grad():
            out = model(tensor)
        # postprocess returns a list (one dict per image in the batch) with
        # keys "boxes", "scores", "labels" as torch tensors (see detection.py).
        dets = postprocess(out, img_size, score_thr=score_thr)[0]
        elapsed = time.time() - t0

        # map detections back to original image coordinates (inverse letterbox)
        inv = np.linalg.inv(m)
        results = []
        boxes = dets["boxes"].numpy()
        scores = dets["scores"].numpy()
        labels = dets["labels"].numpy()
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            pts = np.array([[x1, y1, 1], [x2, y2, 1]]).T
            orig = inv @ pts
            ox1, oy1 = orig[0, 0] / orig[2, 0], orig[1, 0] / orig[2, 0]
            ox2, oy2 = orig[0, 1] / orig[2, 1], orig[1, 1] / orig[2, 1]
            results.append({
                "class_name": class_names[int(label)] if int(label) < len(class_names) else str(label),
                "score": float(score),
                "bbox_xyxy": [float(ox1), float(oy1), float(ox2), float(oy2)],
            })

        return {
            "ok": True,
            "message": f"Inference ran on checkpoint {Path(status.checkpoint_path).name}.",
            "detections": results,
            "inference_time_s": round(elapsed, 4),
            "img_size": img_size,
        }
    except Exception as e:
        return {"ok": False, "message": f"Inference failed: {e}", "detections": []}
