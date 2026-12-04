# ForgeSight — Intelligent Vision & Robotics Platform

A six-page Streamlit frontend built on top of the existing
`augle-ai-intern-assignment` pipeline (dataset/COCO tooling, the from-scratch
PyTorch detector, and the agentic RAG auditor). The backend files in this
folder are unchanged except where noted below.

> **Read this first — verification status (same spirit as the backend's own
> README).** The sandbox this app was built in has **no internet access** and
> **no PyTorch/Streamlit/Plotly/ChromaDB/Anthropic SDK installed**. So:
>
> * ✅ **Executed and verified here:** the synthetic dataset was regenerated
>   for real (`scripts/make_synthetic_dataset.py`, 150 images, 418
>   annotations — matches the committed `annotations.json`); the real
>   `audit_tools.py` functions were run against it end-to-end
>   (`runs/synthetic_smoke/audit_report.json` is genuine tool output, not
>   invented); `coco_utils.load_coco`, the dataset/metrics/audit service
>   layers, and the bounding-box drawing code were imported and exercised
>   directly against the real data (see the test transcript in the PR/chat —
>   reproduced below) and produced correct results (e.g. the annotated image
>   round-trip was visually confirmed).
> * ⚠️ **Written but NOT executed here (needs your machine):** every
>   Streamlit page itself (Streamlit isn't installed in this sandbox), the
>   `train.py` run and anything depending on PyTorch (model loading, live
>   inference in Vision Inspection Studio), and the live Anthropic/ChromaDB
>   RAG path. All code paths are syntax-checked (`py_compile`) and the
>   non-Streamlit logic they call was independently tested, but you should
>   run the app once locally and watch the terminal for import errors before
>   relying on it.
> * **No trained checkpoint ships with this project** — the original repo
>   never produced `best.pt`/`last.pt` either (no GPU/disk budget in its own
>   sandbox). Model Predictions will correctly report "no checkpoint found"
>   until you run a real training job.

## 1. What's new vs. the original repo

```
frontend/                      ← NEW: the ForgeSight Streamlit app
  app.py                       entry point (routes to Overview)
  pages/
    1_Overview.py
    2_Dataset_Explorer.py
    3_Training_Runs.py
    4_Model_Predictions.py
    5_AI_Audit.py
    6_Settings.py
  components/                  sidebar, header, metric cards, charts, galleries
  utils/                        data/metrics/model/audit service layers
  styles/theme.css              charcoal + warm-neutral design system
  requirements.txt              streamlit, plotly, pandas
  .streamlit/config.toml        dark theme fallback

data_synth/images/              ← NEW: 150 real images regenerated from
                                  scripts/make_synthetic_dataset.py (the
                                  committed annotations.json already matched
                                  this exact seed/count, but the image files
                                  themselves were not included in the ZIP)

runs/synthetic_smoke/           ← NEW: the README's documented real 40-epoch
  metrics.jsonl, summary.json      run, copied from examples/ so Training
                                    Runs has genuine history to show
  audit_report.json              ← NEW: real output of audit_tools.py run
                                    against the regenerated dataset
```

Everything else (`train.py`, `dataset.py`, `detection.py`, `audit_tools.py`,
`llm_auditor.py`, `coco_utils.py`, `collect_and_annotate.py`, `tests/`) is
untouched.

## 2. Installation (Windows CMD)

```cmd
cd ForgeSight
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r frontend\requirements.txt
```

(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`, same pip
commands.)

If you don't need live training or the LLM auditor right now, you can skip
the heavier backend deps and just install what the UI needs to browse the
dataset and audit findings:

```cmd
pip install opencv-python-headless numpy pycocotools
pip install -r frontend\requirements.txt
```

## 3. Launch

```cmd
streamlit run frontend\app.py
```

Opens at `http://localhost:8501`. The sidebar and top bar are identical on
every page; only the main content changes.

## 4. Train a model (optional, needed for live inference)

```cmd
pip install torch tensorboard
python train.py --coco data_synth\annotations.json --images data_synth\images --run-name forgesight_run --epochs 40 --base-channels 16 --batch-size 8 --patience 10
```

Or use the **Launch New Run** tab on the Training Runs page, which runs this
same command as a subprocess (blocking — fine for short CPU smoke runs, use
a terminal for longer ones).

Once a run produces `runs/<name>/best.pt`, the Overview, Training Runs, and
Vision Inspection Studio pages will pick it up automatically on next reload.

## 5. Enable the AI Assistant (optional)

The AI Audit page's deterministic findings (class imbalance, small boxes,
integrity, training health) work with no API key — they call `audit_tools.py`
directly. For natural-language Q&A, set an Anthropic key:

```cmd
set ANTHROPIC_API_KEY=sk-ant-...
```

or paste it into the Settings page (session-only, not written to disk).
`utils/audit_service.ask_assistant()` is a thin, clearly-labelled stub: it
reports honestly if the key or `anthropic`/`chromadb` packages are missing,
and currently points you at `llm_auditor.py`'s own CLI (`ask`/`demo`
commands) for a live run rather than silently faking an answer. Wiring it to
call `AuditorAgent.ask()` directly is a small, well-isolated next step if you
want chat fully inline.

## 6. Pointing at a different dataset/run directory

```cmd
set FORGESIGHT_PROJECT_ROOT=C:\path\to\your\project
```

`frontend/utils/paths.py` resolves everything (dataset, runs, checkpoints)
relative to this.

## 7. Known limitations

* No checkpoint ships with this project (see above) — Vision Inspection
  Studio needs a local training run first.
* The only logged run is the synthetic smoke run on the OpenCV-drawn
  dataset. It validates the pipeline, not real-world robot-arm accuracy
  (the backend README says the same).
* `audit_service.ask_assistant()` does not yet call the live RAG agent
  in-process; see §5.
* The app was not run inside an actual Streamlit server in this sandbox
  (no internet to install it). Please run it locally and report any import
  error — the surrounding service-layer code it depends on has been unit-
  tested directly, which should make such errors shallow (missing import,
  wrong kwarg name) rather than structural.
