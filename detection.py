"""Single-stage grid detector: target encoding, loss, decoding, NMS and mAP.

Prediction format
-----------------
The network emits ``[B, 5 + C, S, S]`` where ``S = img_size / stride``:

* channel 0      objectness logit
* channels 1-2   (tx, ty): sigmoid -> centre offset inside the cell
* channels 3-4   (tw, th): sigmoid -> box width/height as a fraction of the image
* channels 5..   class logits

A ground-truth box is assigned to the single cell containing its centre. If two
boxes collide on one cell the larger one wins (documented limitation).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-7


# --------------------------------------------------------------------------- box math
def box_area(b: torch.Tensor) -> torch.Tensor:
    return (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU of ``(N,4)`` and ``(M,4)`` xyxy boxes -> ``(N,M)``."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return inter / (union + EPS)


def giou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise generalised IoU of two ``(N,4)`` xyxy tensors."""
    lt, rb = torch.max(a[:, :2], b[:, :2]), torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = box_area(a) + box_area(b) - inter
    iou = inter / (union + EPS)
    c_lt, c_rb = torch.min(a[:, :2], b[:, :2]), torch.max(a[:, 2:], b[:, 2:])
    c_area = (c_rb - c_lt).clamp(min=0).prod(-1)
    return iou - (c_area - union) / (c_area + EPS)


# --------------------------------------------------------------------------- encode / decode
def decode_boxes(out: torch.Tensor, img_size: int) -> torch.Tensor:
    """Raw head output ``[B, 5+C, S, S]`` -> xyxy boxes ``[B, S, S, 4]`` in pixels."""
    _, _, s, _ = out.shape
    stride = img_size / s
    gy, gx = torch.meshgrid(torch.arange(s, device=out.device), torch.arange(s, device=out.device), indexing="ij")
    cx = (gx + torch.sigmoid(out[:, 1])) * stride
    cy = (gy + torch.sigmoid(out[:, 2])) * stride
    w = torch.sigmoid(out[:, 3]) * img_size
    h = torch.sigmoid(out[:, 4]) * img_size
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def encode_targets(
    boxes: Sequence[torch.Tensor], labels: Sequence[torch.Tensor], grid: int, img_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign GT boxes to grid cells. Returns (pos_mask, gt_boxes ``[B,S,S,4]``, gt_cls ``[B,S,S]``)."""
    b = len(boxes)
    pos = torch.zeros(b, grid, grid, dtype=torch.bool, device=device)
    gt_box = torch.zeros(b, grid, grid, 4, device=device)
    gt_cls = torch.zeros(b, grid, grid, dtype=torch.long, device=device)
    stride = img_size / grid
    for n in range(b):
        bx, lb = boxes[n].to(device), labels[n].to(device)
        if len(bx) == 0:
            continue
        areas = box_area(bx)
        for k in torch.argsort(areas):  # ascending: larger boxes written last, so they win collisions
            cx, cy = (bx[k, 0] + bx[k, 2]) / 2, (bx[k, 1] + bx[k, 3]) / 2
            j = int(torch.clamp((cx / stride).floor(), 0, grid - 1))
            i = int(torch.clamp((cy / stride).floor(), 0, grid - 1))
            pos[n, i, j], gt_box[n, i, j], gt_cls[n, i, j] = True, bx[k], lb[k]
    return pos, gt_box, gt_cls


# --------------------------------------------------------------------------- loss
def sigmoid_focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0
) -> torch.Tensor:
    """Per-element focal loss (Lin et al., 2017). Down-weights the many easy negative cells."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    a_t = alpha * targets + (1 - alpha) * (1 - targets)
    return a_t * (1 - p_t) ** gamma * ce


class DetectionLoss(nn.Module):
    """Focal objectness + (GIoU + normalised L1) box regression + cross-entropy classification.

    Why this combination: a grid detector sees ~S*S negatives per image and only a
    handful of positives, so plain BCE objectness collapses to "nothing here";
    focal loss fixes the imbalance. GIoU keeps a gradient even when the predicted
    and true boxes do not overlap (IoU would be flat zero), and the small L1 term
    stabilises the first epochs. Positive-cell terms are averaged over positives.
    """

    def __init__(self, img_size: int, w_obj: float = 1.0, w_box: float = 5.0, w_cls: float = 1.0) -> None:
        super().__init__()
        self.img_size, self.w_obj, self.w_box, self.w_cls = img_size, w_obj, w_box, w_cls

    def forward(
        self, out: torch.Tensor, boxes: Sequence[torch.Tensor], labels: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        grid = out.shape[-1]
        pos, gt_box, gt_cls = encode_targets(boxes, labels, grid, self.img_size, out.device)
        n_pos = int(pos.sum())

        obj_loss = sigmoid_focal_loss(out[:, 0], pos.float()).sum() / max(n_pos, 1)
        if n_pos:
            pred_box = decode_boxes(out, self.img_size)[pos]
            tgt_box = gt_box[pos]
            giou_loss = (1.0 - giou(pred_box, tgt_box)).mean()
            l1_loss = F.l1_loss(pred_box / self.img_size, tgt_box / self.img_size)
            box_loss = giou_loss + l1_loss
            cls_loss = F.cross_entropy(out[:, 5:].permute(0, 2, 3, 1)[pos], gt_cls[pos])
        else:
            box_loss = cls_loss = out.sum() * 0.0  # keeps the autograd graph valid

        total = self.w_obj * obj_loss + self.w_box * box_loss + self.w_cls * cls_loss
        parts = {"obj": float(obj_loss), "box": float(box_loss), "cls": float(cls_loss), "total": float(total)}
        return total, parts


# --------------------------------------------------------------------------- inference
def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> torch.Tensor:
    """Greedy NMS; returns kept indices sorted by descending score."""
    order = torch.argsort(scores, descending=True)
    keep: list[int] = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return torch.as_tensor(keep, dtype=torch.long, device=boxes.device)


@torch.no_grad()
def postprocess(
    out: torch.Tensor, img_size: int, score_thr: float = 0.05, nms_iou: float = 0.5, max_det: int = 100
) -> list[dict[str, torch.Tensor]]:
    """Raw output -> per-image detections after thresholding and class-wise NMS."""
    boxes = decode_boxes(out, img_size).clamp(0, img_size)
    obj = torch.sigmoid(out[:, 0])
    cls_p = F.softmax(out[:, 5:], dim=1)
    cls_score, cls_id = cls_p.max(dim=1)
    scores = obj * cls_score
    results = []
    for n in range(out.shape[0]):
        b, s, c = boxes[n].reshape(-1, 4), scores[n].reshape(-1), cls_id[n].reshape(-1)
        m = s >= score_thr
        b, s, c = b[m], s[m], c[m]
        if len(s):
            offset = c.to(b.dtype)[:, None] * (img_size + 1)  # separate classes for NMS
            k = nms(b + offset, s, nms_iou)[:max_det]
            b, s, c = b[k], s[k], c[k]
        results.append({"boxes": b.cpu(), "scores": s.cpu(), "labels": c.cpu()})
    return results


# --------------------------------------------------------------------------- metrics
def _average_precision(tp: np.ndarray, n_gt: int) -> float:
    """All-point interpolated AP (area under the monotone precision envelope)."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall, precision = ctp / n_gt, ctp / np.maximum(ctp + cfp, EPS)
    mrec, mpre = np.concatenate([[0.0], recall, [1.0]]), np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_map(
    preds: Sequence[dict[str, torch.Tensor]],
    gts: Sequence[dict[str, torch.Tensor]],
    num_classes: int,
    iou_thresholds: Sequence[float] = tuple(np.round(np.arange(0.5, 0.96, 0.05), 2)),
) -> dict[str, float]:
    """mAP@0.5 and mAP@[0.5:0.95] plus per-class AP@0.5 (classes without GT are skipped)."""
    aps = np.full((len(iou_thresholds), num_classes), np.nan)
    for ti, thr in enumerate(iou_thresholds):
        for c in range(num_classes):
            records: list[tuple[float, int]] = []
            n_gt = 0
            for p, g in zip(preds, gts):
                g_mask, p_mask = g["labels"] == c, p["labels"] == c
                g_boxes, p_boxes, p_scores = g["boxes"][g_mask], p["boxes"][p_mask], p["scores"][p_mask]
                n_gt += len(g_boxes)
                order = torch.argsort(p_scores, descending=True)
                p_boxes, p_scores = p_boxes[order], p_scores[order]
                used = torch.zeros(len(g_boxes), dtype=torch.bool)
                ious = box_iou(p_boxes, g_boxes) if len(p_boxes) and len(g_boxes) else None
                for k in range(len(p_boxes)):
                    hit = 0
                    if ious is not None:
                        iou_k = ious[k].clone()
                        iou_k[used] = -1
                        best = int(iou_k.argmax())
                        if iou_k[best] >= thr:
                            used[best], hit = True, 1
                    records.append((float(p_scores[k]), hit))
            records.sort(key=lambda r: -r[0])
            aps[ti, c] = _average_precision(np.array([r[1] for r in records], dtype=np.float64), n_gt)
    per_class = aps[0]
    valid = ~np.isnan(aps).all(axis=0)
    result = {
        "map50": float(np.nanmean(aps[0][valid])) if valid.any() else 0.0,
        "map50_95": float(np.nanmean(aps[:, valid])) if valid.any() else 0.0,
    }
    result.update({f"ap50_class{c}": (float(per_class[c]) if valid[c] else float("nan")) for c in range(num_classes)})
    return result
