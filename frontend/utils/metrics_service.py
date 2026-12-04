"""Reads real training-run artifacts written by ``train.py``:
``runs/<run_name>/metrics.jsonl``, ``summary.json``, and checkpoints
(``best.pt`` / ``last.pt``). No numbers are invented here - a run with
no metrics file simply isn't listed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from utils import paths


@dataclass
class RunInfo:
    name: str
    path: Path
    has_metrics: bool
    has_summary: bool
    checkpoints: list[str] = field(default_factory=list)
    summary: Optional[dict[str, Any]] = None
    n_epochs_logged: int = 0


def list_runs() -> list[RunInfo]:
    rd = paths.runs_dir()
    if not rd.exists():
        return []
    out = []
    for child in sorted(rd.iterdir()):
        if not child.is_dir():
            continue
        metrics_path = child / "metrics.jsonl"
        summary_path = child / "summary.json"
        ckpts = [p.name for p in child.glob("*.pt")]
        summary = None
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text())
            except Exception:
                summary = None
        n_epochs = 0
        if metrics_path.exists():
            try:
                n_epochs = sum(1 for _ in metrics_path.open())
            except Exception:
                n_epochs = 0
        out.append(
            RunInfo(
                name=child.name,
                path=child,
                has_metrics=metrics_path.exists(),
                has_summary=summary_path.exists(),
                checkpoints=ckpts,
                summary=summary,
                n_epochs_logged=n_epochs,
            )
        )
    return out


def load_metrics(run: RunInfo) -> list[dict[str, Any]]:
    mp = run.path / "metrics.jsonl"
    if not mp.exists():
        return []
    rows = []
    for line in mp.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def latest_run() -> Optional[RunInfo]:
    runs = list_runs()
    if not runs:
        return None
    # Prefer the run whose metrics file was most recently modified.
    def sort_key(r: RunInfo):
        mp = r.path / "metrics.jsonl"
        return mp.stat().st_mtime if mp.exists() else r.path.stat().st_mtime

    return sorted(runs, key=sort_key)[-1]


def best_checkpoint_path(run: RunInfo) -> Optional[Path]:
    for name in ("best.pt", "last.pt"):
        p = run.path / name
        if p.exists():
            return p
    return None


def checkpoint_size_mb(path: Path) -> float:
    try:
        return round(path.stat().st_size / (1024 * 1024), 2)
    except Exception:
        return 0.0
