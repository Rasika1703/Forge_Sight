import numpy as np
import pytest
import torch

import detection as det
from train import DetectorNet, count_parameters


def test_forward_shape_and_no_pretrained():
    m = DetectorNet(num_classes=3, base_channels=8)
    out = m(torch.randn(2, 3, 128, 128))
    assert out.shape == (2, 8, 8, 8)  # stride 16, 5+3 channels
    assert count_parameters(m) > 0
    assert not any("resnet" in type(x).__name__.lower() for x in m.modules())


def test_head_objectness_prior():
    m = DetectorNet(3, 8)
    assert torch.sigmoid(m.head.bias[0]).item() == pytest.approx(0.01, abs=2e-3)


def test_giou_known_values():
    a = torch.tensor([[0.0, 0, 10, 10]])
    assert det.giou(a, a).item() == pytest.approx(1.0, abs=1e-5)
    b = torch.tensor([[5.0, 0, 15, 10]])  # IoU 1/3, enclosing area 150, union 150
    assert det.giou(a, b).item() == pytest.approx(1 / 3, abs=1e-5)
    far = torch.tensor([[20.0, 0, 30, 10]])  # disjoint -> negative
    assert det.giou(a, far).item() < 0


def test_encode_targets_cell_and_collision():
    boxes = [torch.tensor([[10.0, 10, 30, 30], [12, 12, 20, 20]])]  # same centre cell (stride 32): larger wins
    labels = [torch.tensor([1, 2])]
    pos, gt_box, gt_cls = det.encode_targets(boxes, labels, grid=4, img_size=128, device=torch.device("cpu"))
    assert pos.sum() == 1 and pos[0, 0, 0]
    assert gt_cls[0, 0, 0] == 1 and gt_box[0, 0, 0].tolist() == [10, 10, 30, 30]


def _perfect_output(box, cls, grid, img_size, n_cls):
    """Craft a raw head output that decodes exactly to ``box``."""
    out = torch.full((1, 5 + n_cls, grid, grid), -12.0)
    stride = img_size / grid
    cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
    j, i = int(cx // stride), int(cy // stride)
    logit = lambda p: float(np.log(p / (1 - p)))
    out[0, 0, i, j] = 12.0
    out[0, 1, i, j], out[0, 2, i, j] = logit(cx / stride - j), logit(cy / stride - i)
    out[0, 3, i, j], out[0, 4, i, j] = logit(w / img_size), logit(h / img_size)
    out[0, 5 + cls, i, j] = 12.0
    return out


def test_decode_roundtrip_and_low_loss_on_perfect_prediction():
    box = [42.0, 26.0, 90.0, 74.0]
    out = _perfect_output(box, 1, 8, 128, 3)
    dec = det.decode_boxes(out, 128)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ci, cj = int(cy // 16), int(cx // 16)
    assert torch.allclose(dec[0, ci, cj], torch.tensor(box), atol=1e-2)
    loss_fn = det.DetectionLoss(128)
    loss, parts = loss_fn(out, [torch.tensor([box])], [torch.tensor([1])])
    assert parts["total"] < 0.05
    wrong, wparts = loss_fn(out, [torch.tensor([[10.0, 90, 50, 120]])], [torch.tensor([2])])
    assert wparts["total"] > 1.0


def test_loss_backward_gives_finite_grads_and_handles_empty_targets():
    m = DetectorNet(3, 8)
    loss_fn = det.DetectionLoss(128)
    x = torch.randn(2, 3, 128, 128)
    loss, _ = loss_fn(
        m(x),
        [torch.tensor([[10.0, 10, 60, 60]]), torch.zeros(0, 4)],
        [torch.tensor([0]), torch.zeros(0, dtype=torch.long)],
    )
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    m.zero_grad()
    loss, parts = loss_fn(m(x), [torch.zeros(0, 4)] * 2, [torch.zeros(0, dtype=torch.long)] * 2)
    loss.backward()  # graph stays valid with no positives
    assert parts["box"] == 0.0


def test_nms_suppresses_overlap_only_within_class():
    boxes = torch.tensor([[0.0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
    keep = det.nms(boxes, torch.tensor([0.9, 0.8, 0.7]), 0.5)
    assert keep.tolist() == [0, 2]


def test_map_perfect_and_empty():
    gt = [{"boxes": torch.tensor([[0.0, 0, 10, 10]]), "labels": torch.tensor([0])}]
    perfect = [{"boxes": torch.tensor([[0.0, 0, 10, 10]]), "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}]
    none = [{"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)}]
    assert det.compute_map(perfect, gt, 1)["map50"] == pytest.approx(1.0)
    assert det.compute_map(none, gt, 1)["map50"] == 0.0


def test_map_penalises_false_positive_ranked_first():
    gt = [{"boxes": torch.tensor([[0.0, 0, 10, 10]]), "labels": torch.tensor([0])}]
    preds = [
        {
            "boxes": torch.tensor([[50.0, 50, 60, 60], [0, 0, 10, 10]]),
            "scores": torch.tensor([0.9, 0.5]),
            "labels": torch.tensor([0, 0]),
        }
    ]
    assert det.compute_map(preds, gt, 1)["map50"] == pytest.approx(0.5)
