# ForgeSight — Intelligent Vision & Robotics Platform

ForgeSight is a Streamlit-based dashboard built around the Augle AI Intern Assignment pipeline. It provides a visual interface for exploring datasets, monitoring training runs, inspecting model predictions, and reviewing AI-powered dataset audit results.

The application connects to the existing computer vision pipeline, which includes COCO dataset utilities, a custom PyTorch detector, and an agentic RAG auditing system.

## 1. Dashboard Overview

The frontend contains six pages, each designed for a different part of the workflow.

| Page | Purpose |
|---|---|
| Overview | Displays dataset summaries, project statistics, and available training information |
| Dataset Explorer | Browse images, annotations, categories, and bounding boxes |
| Training Runs | View training history, metrics, and available checkpoints |
| Vision Inspection Studio | Inspect images and run model predictions when a trained checkpoint is available |
| AI Audit | Review dataset integrity, class distribution, suspicious boxes, and training health |
| Settings | Configure application paths and optional AI service credentials |

The interface uses a dark charcoal and warm-neutral visual theme. Shared components provide consistent navigation, page headers, metric cards, charts, and image galleries.

## 2. Project Structure

The original backend pipeline is retained. The Streamlit frontend and its supporting files are organized separately.

```text
ForgeSight/
│
├── frontend/
│   ├── app.py
│   │
│   ├── pages/
│   │   ├── 1_Overview.py
│   │   ├── 2_Dataset_Explorer.py
│   │   ├── 3_Training_Runs.py
│   │   ├── 4_Model_Predictions.py
│   │   ├── 5_AI_Audit.py
│   │   └── 6_Settings.py
│   │
│   ├── components/
│   │   ├── sidebar.py
│   │   ├── header.py
│   │   ├── metric_cards.py
│   │   ├── charts.py
│   │   └── image_gallery.py
│   │
│   ├── utils/
│   │   ├── data_loader.py
│   │   ├── metrics_service.py
│   │   ├── model_service.py
│   │   ├── audit_service.py
│   │   ├── paths.py
│   │   └── common.py
│   │
│   ├── styles/
│   │   └── theme.css
│   │
│   ├── .streamlit/
│   │   └── config.toml
│   │
│   └── requirements.txt
│
├── data_synth/
│   └── images/
│
├── runs/
│   └── synthetic_smoke/
│       ├── metrics.jsonl
│       ├── summary.json
│       └── audit_report.json
│
├── collect_and_annotate.py
├── dataset.py
├── detection.py
├── train.py
├── llm_auditor.py
├── audit_tools.py
├── coco_utils.py
│
├── scripts/
├── tests/
├── examples/
├── requirements.txt
├── README.md
└── FORGESIGHT_README.md
```

The frontend uses separate service modules to access dataset information, metrics, model checkpoints, and audit results. This keeps Streamlit page code separate from the underlying pipeline logic.

## 3. Installation

### Requirements

- Python 3.12
- Git
- Internet access to install dependencies
- Windows, Linux, or macOS

### Windows setup

Open a terminal in the project directory:

```cmd
cd ForgeSight

python -m venv .venv
.venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r frontend\requirements.txt
```

### Linux / macOS setup

```bash
cd ForgeSight

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r frontend/requirements.txt
```

If you only want to explore the dashboard using the available dataset and audit examples, a smaller installation may be sufficient:

```bash
pip install opencv-python-headless numpy pycocotools
pip install -r frontend/requirements.txt
```

Full model training and live inference require the relevant backend dependencies, particularly PyTorch.

## 4. Launching the Dashboard

Start the Streamlit application from the project root:

**Windows**

```cmd
streamlit run frontend\app.py
```

**Linux / macOS**

```bash
streamlit run frontend/app.py
```

The dashboard will normally be available at:

```text
http://localhost:8501
```

The sidebar provides navigation between all six pages. The shared header and design components remain consistent throughout the application.

## 5. Training and Model Predictions

The dashboard can display training information from the available run directories.

However, a trained model checkpoint is not included in the repository. To enable live model inference, first run a training job.

Install the required training dependencies:

```bash
pip install torch tensorboard
```

Generate the synthetic dataset if it is not already available:

```bash
python scripts/make_synthetic_dataset.py --out data_synth --n 150
```

Start training:

```bash
python train.py \
  --coco data_synth/annotations.json \
  --images data_synth/images \
  --run-name forgesight_run \
  --epochs 40 \
  --base-channels 16 \
  --batch-size 8 \
  --patience 10
```

The training process generates run metrics and model checkpoints.

Once `best.pt` is available under the corresponding run directory, the dashboard can discover it on reload. The Vision Inspection Studio requires a compatible trained checkpoint before it can perform live predictions.

For longer training jobs, running the command directly in a terminal is recommended. The Training Runs page also provides a way to launch a new run, but that operation runs as a subprocess and may block the Streamlit interaction while training is active.

## 6. AI Audit and Assistant

The AI Audit page provides access to the deterministic auditing functions implemented in `audit_tools.py`.

Available checks include:

- Category distribution and class imbalance.
- Suspiciously small bounding boxes.
- Annotation integrity.
- Training loss and metric trends.
- Potential training-health issues.

These numerical checks do not require an LLM API key.

### Natural-language auditing

The backend RAG pipeline supports natural-language questions using ChromaDB retrieval and Anthropic tool calling.

To enable the live backend CLI, configure an Anthropic API key.

**Windows PowerShell**

```powershell
$env:ANTHROPIC_API_KEY="your-api-key"
```

**Linux / macOS**

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

The frontend's `audit_service.ask_assistant()` currently provides a clearly identified placeholder rather than a live in-process connection to the RAG agent. For live natural-language auditing, use the backend `llm_auditor.py` CLI.

This distinction is intentional: the dashboard does not present simulated LLM responses as real model-generated answers.

The Settings page also supports session-only credential entry. Such values are not intended to be persisted to disk.

## 7. Dataset and Run Configuration

ForgeSight uses a centralized path resolver in:

```text
frontend/utils/paths.py
```

To point the application to another project directory, configure:

**Windows PowerShell**

```powershell
$env:FORGESIGHT_PROJECT_ROOT="C:\path\to\your\project"
```

**Linux / macOS**

```bash
export FORGESIGHT_PROJECT_ROOT="/path/to/your/project"
```

Dataset files, training runs, and checkpoints are resolved relative to the configured project root.

## 8. Verification Status

The dashboard was developed in an environment without internet access and without Streamlit, PyTorch, Plotly, ChromaDB, or the Anthropic SDK installed. Consequently, verification was performed at different levels.

### Tested components

- Synthetic dataset generation: 150 images and 418 annotations.
- COCO loading and validation.
- Existing Python audit tools against the generated dataset.
- Dataset, metrics, and audit service logic.
- Bounding-box drawing and image annotation rendering.
- Python syntax compilation of the application code.

The generated audit report is saved at:

```text
runs/synthetic_smoke/audit_report.json
```

### Components requiring a local run

The following have not been executed inside a live Streamlit server in the development environment:

- Streamlit page rendering and navigation.
- PyTorch model loading and live inference.
- Training from the dashboard.
- Live ChromaDB and Anthropic integration through the dashboard.

The service-layer logic was tested separately, but this does not replace testing the complete application in a local Streamlit environment.

## 9. Known Limitations

- No trained checkpoint is included. Live predictions require a training run first.
- The available training history comes from synthetic OpenCV-generated images, not real industrial images.
- The dashboard's natural-language assistant is not yet connected directly to `AuditorAgent.ask()`.
- Live model inference requires the relevant PyTorch dependencies and a compatible checkpoint.
- The Streamlit application still needs a complete local runtime test.
- The dashboard displays the available project data; it does not claim that pending external integrations have been executed.

## 10. Future Improvements

Potential next improvements include:

- Connect the dashboard directly to the live RAG auditor.
- Add checkpoint selection and model comparison.
- Support interactive annotation correction.
- Add real-time inference and prediction confidence visualization.
- Provide richer experiment comparisons across training runs.
- Add exportable dataset-quality and training reports.
- Add integration tests for the complete Streamlit application.

---

**Repository:** [ForgeSight — GitHub](https://github.com/Rasika1703/Forge_Sight)

**Project:** Intelligent Vision & Robotics Platform

**Assignment:** Augle AI Intern — AI/ML Engineering Track