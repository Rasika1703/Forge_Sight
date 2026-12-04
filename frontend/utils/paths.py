"""Central path resolution so the frontend works regardless of where the
``augle-ai-intern-assignment`` backend repo sits relative to ``frontend/``.

Resolution order:
1. ``FORGESIGHT_PROJECT_ROOT`` environment variable, if set.
2. A sibling directory next to ``frontend/`` named ``augle-ai-intern-assignment``.
3. The parent of ``frontend/`` itself (i.e. the backend files were merged
   directly into the project root, with ``frontend/`` as a subfolder).

Nothing here raises on a missing backend - pages are responsible for showing
an honest "not found" state rather than crashing the whole app.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parents[1]


def _candidates() -> list[Path]:
    env = os.environ.get("FORGESIGHT_PROJECT_ROOT")
    out = []
    if env:
        out.append(Path(env).expanduser().resolve())
    out.append(FRONTEND_DIR.parent / "augle-ai-intern-assignment")
    out.append(FRONTEND_DIR.parent)
    return out


def find_project_root() -> Path | None:
    for c in _candidates():
        if (c / "coco_utils.py").exists() and (c / "audit_tools.py").exists():
            return c
    return None


PROJECT_ROOT = find_project_root()

if PROJECT_ROOT is not None and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def data_synth_dir() -> Path | None:
    if PROJECT_ROOT is None:
        return None
    d = PROJECT_ROOT / "data_synth"
    return d if d.exists() else None


def runs_dir() -> Path:
    if PROJECT_ROOT is None:
        return FRONTEND_DIR / "runs"
    return PROJECT_ROOT / "runs"


def coco_path() -> Path | None:
    d = data_synth_dir()
    if d is None:
        return None
    p = d / "annotations.json"
    return p if p.exists() else None


def images_dir() -> Path | None:
    d = data_synth_dir()
    if d is None:
        return None
    p = d / "images"
    return p if p.exists() else None
