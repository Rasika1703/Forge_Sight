"""Draws bounding boxes + labels on an image (for ground-truth inspection and
for live model predictions). Pure OpenCV/PIL - no torch dependency here."""
from __future__ import annotations

import cv2
import numpy as np

PALETTE_BGR = [
    (98, 139, 214),    # accent (BGR of #D68B62)
    (200, 155, 169),   # muted lavender-ish fallback (BGR of #A99BC8)
    (138, 168, 118),   # success (BGR of #76A88A)
    (90, 164, 215),     # warning (BGR of #D7A45A)
]


def draw_annotations(image_bgr: np.ndarray, boxes: list[list[float]], labels: list[str],
                      scores: list[float] | None = None, color_key: list[int] | None = None) -> np.ndarray:
    out = image_bgr.copy()
    for i, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        key = color_key[i] if color_key else (hash(label) % len(PALETTE_BGR))
        color = PALETTE_BGR[key % len(PALETTE_BGR)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = label if not scores else f"{label} {scores[i]:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(out, text, (x1 + 4, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (23, 23, 25), 1, cv2.LINE_AA)
    return out


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = box
    return [x, y, x + w, y + h]
