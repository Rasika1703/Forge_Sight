import json

import numpy as np
import pytest
import torch

import train as tr
from helpers import make_coco_dir


def _cfg(tmp_path, coco, **kw):
    base = dict(
        coco=str(coco),
        images=str(tmp_path / "images"),
        runs_dir=str(tmp_path / "runs"),
        run_name="t",
        epochs=3,
        batch_size=4,
        img_size=128,
        base_channels=8,
        warmup_epochs=1,
        patience=5,
        tracker="tensorboard",
        n_log_images=2,
        val_fraction=0.25,
        seed=3,
    )
    base.update(kw)
    return tr.TrainConfig(**base)


def test_early_stopping_min_and_max_modes():
    es = tr.EarlyStopping(patience=2, min_delta=0.01, mode="min")
    assert [es.step(v) for v in (1.0, 0.9, 0.895, 0.9)] == [True, True, False, False]
    assert es.should_stop and es.best == 0.9
    mx = tr.EarlyStopping(2, 0.0, "max")
    assert mx.step(0.5) and not mx.step(0.4) and not mx.should_stop and not mx.step(0.4) and mx.should_stop
    assert not tr.EarlyStopping(1, 0.0, "min").step(float("nan"))


def test_scheduler_warmup_then_cosine():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1.0)
    sch = tr.build_scheduler(opt, epochs=10, warmup_epochs=2)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[2] == pytest.approx(1.0, abs=1e-6) and lrs[-1] < lrs[3] < 1.0 + 1e-9


def test_seed_makes_model_init_identical():
    tr.set_seed(5)
    a = tr.DetectorNet(3, 8)
    tr.set_seed(5)
    b = tr.DetectorNet(3, 8)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_training_run_end_to_end_checkpoint_and_logs(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=12)
    summary = tr.run_training(_cfg(tmp_path, coco))
    run = tmp_path / "runs" / "t"
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3]
    assert all(np.isfinite(r["train_total"]) and np.isfinite(r["val_total"]) for r in rows)
    assert summary["epochs_run"] == 3 and summary["device"] == "cpu"
    assert (run / "checkpoints" / "best.pt").exists() and (run / "checkpoints" / "last.pt").exists()
    assert list((run / "tb").glob("events.out.tfevents.*"))
    # image logging really happened
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run / "tb"), size_guidance={"images": 0, "scalars": 0})
    ea.Reload()
    assert "samples/train_augmented_with_gt" in ea.Tags()["images"]
    assert len(ea.Images("samples/train_augmented_with_gt")) == 3  # one per epoch
    assert "train/total" in ea.Tags()["scalars"] and "val/map50" in ea.Tags()["scalars"]


def test_checkpoint_roundtrip_restores_identical_outputs(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=8)
    tr.run_training(_cfg(tmp_path, coco, epochs=2, tracker="none"))
    ck = tmp_path / "runs" / "t" / "checkpoints" / "last.pt"
    m1 = tr.DetectorNet(3, 8)
    meta = tr.load_checkpoint(ck, m1)
    m2 = tr.DetectorNet(3, 8)
    tr.load_checkpoint(ck, m2)
    m1.eval()
    m2.eval()
    x = torch.randn(1, 3, 128, 128)
    assert torch.equal(m1(x), m2(x)) and meta["epoch"] == 2 and meta["class_names"][0] == "robot arm"


def test_resume_continues_from_saved_epoch(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=8)
    tr.run_training(_cfg(tmp_path, coco, epochs=2, tracker="none"))
    ck = tmp_path / "runs" / "t" / "checkpoints" / "last.pt"
    s = tr.run_training(_cfg(tmp_path, coco, epochs=3, tracker="none", resume=str(ck)))
    rows = [json.loads(l) for l in (tmp_path / "runs" / "t" / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3] and s["epochs_run"] == 3


def test_early_stopping_triggers_in_loop(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=8)
    s = tr.run_training(_cfg(tmp_path, coco, epochs=30, patience=1, min_delta=1e6, tracker="none"))
    assert s["stop_reason"].startswith("early_stopping") and s["epochs_run"] < 30


def test_training_is_reproducible(tmp_path):
    coco = make_coco_dir(tmp_path, n_images=8)
    a = tr.run_training(_cfg(tmp_path, coco, epochs=2, tracker="none", run_name="a"))
    b = tr.run_training(_cfg(tmp_path, coco, epochs=2, tracker="none", run_name="b"))
    assert a["final_metrics"]["train_total"] == pytest.approx(b["final_metrics"]["train_total"], rel=1e-6)
    assert a["final_metrics"]["val_total"] == pytest.approx(b["final_metrics"]["val_total"], rel=1e-6)


def test_model_overfits_one_batch(tmp_path):
    """The loss must actually go down under our manual loop -- guards against broken gradients."""
    from dataset import CocoDetectionDataset, CocoIndex, PreprocessConfig, collate_fn
    from detection import DetectionLoss

    coco = make_coco_dir(tmp_path, n_images=4)
    idx = CocoIndex(coco, tmp_path / "images")
    pre = PreprocessConfig(img_size=128)
    batch = collate_fn([CocoDetectionDataset(idx, idx.valid_ids, pre)[i] for i in range(4)])
    tr.set_seed(0)
    m = tr.DetectorNet(3, 8)
    crit, opt = DetectionLoss(128), torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss, _ = crit(m(batch["image"]), batch["boxes"], batch["labels"])
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss)
    assert float(loss) < 0.5 * first, (first, float(loss))
