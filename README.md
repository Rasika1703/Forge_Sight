# ForgeSight — AI/ML Engineering Assignment

**Automated Curation, Vision Training & LLM Data Auditing**

ForgeSight is an end-to-end computer vision and data auditing pipeline built for the Augle AI Intern Assignment. It combines browser automation, zero-shot object annotation, custom PyTorch training, and an LLM-powered RAG auditor.

The pipeline focuses on industrial robotic arms and supports three stages:

1. Collect images and generate object annotations.
2. Train a custom CNN detector using PyTorch.
3. Audit dataset quality and training results through an LLM agent with Python tools.

---

## Project Status

The core pipeline has been implemented and tested using a synthetic dataset. Some components that depend on external services and model downloads still require a live run.

| Component | Current status |
|---|---|
| COCO JSON generation and validation | Implemented and tested |
| OpenCV preprocessing and geometry | Implemented and tested |
| Custom PyTorch Dataset and DataLoader | Implemented and tested |
| Custom CNN and training loop | Implemented and tested |
| TensorBoard experiment tracking | Tested |
| ChromaDB indexing and retrieval | Tested |
| Python audit tools | Implemented and tested |
| RAG tool-calling workflow | Tested using a mocked API transport |
| Playwright image collection | Implemented; live scrape pending |
| Grounding DINO and SAM inference | Implemented; live inference pending |
| Live Claude API responses | Pending API credentials |
| W&B tracking | Implemented; not tested in a live run |

**Important:** The training results and audit examples included below come from a synthetic dataset generated with OpenCV. They demonstrate the pipeline's functionality, not its accuracy on real industrial images. No real-world performance results are claimed.

## 1. Architecture

The project connects data collection, model training, and dataset auditing in one workflow.

```text
             PHASE 1: DATA COLLECTION
                       |
                 Playwright
                       |
              Robot-arm images
                       |
              Grounding DINO
                       |
                  SAM masks
                       |
                COCO JSON
                       |
              OpenCV processing
                       |
                       v
              PHASE 2: TRAINING
                       |
                Custom Dataset
                       |
                 DetectorNet
                       |
                Custom Loss
                       |
               PyTorch Training
                       |
              TensorBoard Logs
                       |
                       v
             PHASE 3: DATA AUDITING
                       |
             COCO + Training Logs
                       |
                 Chunking
                       |
                Embeddings
                       |
                  ChromaDB
                       |
               Retrieved Evidence
                       |
                 Claude API
                       |
              Python Audit Tools
                       |
               Audit Report
```

The implementation separates collection, preprocessing, training, detection, and auditing into individual modules. This keeps the main scripts manageable and makes individual components easier to test.

## 2. Project Structure

```text
ForgeSight/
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
│   └── make_synthetic_dataset.py
│
├── frontend/
│   ├── app.py
│   ├── components/
│   ├── pages/
│   ├── utils/
│   └── requirements.txt
│
├── examples/
│   ├── audit_report_offline.json
│   ├── metrics.jsonl
│   ├── retrieval_sample.txt
│   ├── summary.json
│   ├── tensorboard_contents.txt
│   └── training_table.md
│
├── tests/
│
├── requirements.txt
├── pyproject.toml
├── .env.example
├── README.md
└── FORGESIGHT_README.md
```

## 3. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Chromium through Playwright
- Internet access for downloading model weights and external dependencies
- An Anthropic API key for live LLM auditing

A CUDA-compatible GPU is optional. CPU execution is supported, although model inference and training may take longer.

### Installation

```bash
git clone https://github.com/Rasika1703/Forge_Sight.git
cd Forge_Sight

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the Playwright browser:

```bash
playwright install chromium
```

Create the environment file:

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS**

```bash
cp .env.example .env
```

Add the required credentials and configuration values to `.env`. Never commit API keys or other secrets.

### Environment Variables

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Enables live LLM auditing |
| `AUDITOR_MODEL` | Selects the Anthropic model |
| `AUDITOR_EMBEDDER` | Selects `hashing` or `st` embeddings |
| `AUGLE_CONTACT` | Contact information for the scraper User-Agent |
| `WANDB_API_KEY` | Optional W&B authentication |
| `AUGLE_COCO` | COCO dataset directory override |
| `AUGLE_IMAGES` | Image directory override |
| `AUGLE_RUNS_DIR` | Training runs directory override |

Grounding DINO and SAM weights are downloaded when the annotation pipeline is first run. The exact download size depends on the selected model configuration.

## 4. Phase 1 — Image Collection and Annotation

### Image collection

The Playwright collector targets Wikimedia Commons and searches for industrial robotic-arm images.

The collection process:

- Uses browser automation to navigate image search results.
- Extracts image dimensions, MIME type, source page, and licence information.
- Filters out unsuitable images.
- Downloads supported image formats.
- Checks image validity using OpenCV.
- Removes duplicates using SHA-256 hashes.
- Stores image provenance in `manifest.jsonl`.

The collector is resumable and includes rate limiting.

### Zero-shot annotation

Grounding DINO is used to identify objects from text prompts:

```text
robot arm
gripper
robot base
```

SAM is then used to generate segmentation masks from the detected regions.

The annotation pipeline applies confidence filtering, non-maximum suppression, and minimum-area checks. Failed or invalid images are reported separately so that one problematic image does not interrupt the entire collection.

### COCO output

Annotations are saved in COCO JSON format.

The output contains:

- `info`
- `licenses`
- `images`
- `annotations`
- `categories`

Each annotation includes its bounding box, area, segmentation, category ID, and other required fields.

The validation process checks:

- Required COCO fields and data types.
- Unique image and annotation IDs.
- Valid image and category references.
- Positive bounding-box dimensions.
- Bounding boxes within image boundaries.
- Valid polygon coordinates.
- Area consistency.
- Image existence and decodability.

The generated COCO file is also checked with `pycocotools`.

### OpenCV preprocessing

The preprocessing pipeline is implemented in `dataset.py`.

It includes:

- Aspect-ratio-preserving resizing.
- Letterboxing.
- Random rotation, scaling, shear, and translation.
- Horizontal flipping.
- Brightness, contrast, and saturation adjustments.
- Image normalization.

A single transformation matrix is used to transform polygon coordinates. Bounding boxes are then recalculated from the transformed polygons to maintain consistency between image geometry and annotations.

For box-only annotations, rotation produces an axis-aligned bounding-box approximation. Segmentation polygons provide tighter geometry when available.

Random transformations are seeded using the run seed, epoch, and sample index to support reproducibility.

## 5. Phase 2 — Custom PyTorch Training

### Dataset and DataLoader

A custom PyTorch Dataset reads images and annotations directly from COCO JSON.

It handles image loading, preprocessing, target generation, and invalid image cases. The DataLoader supports batching and worker-based loading.

### Custom CNN architecture

The project uses `DetectorNet`, a CNN implemented from scratch. It does not use a pretrained ResNet or another off-the-shelf backbone.

Main architectural decisions:

| Component | Implementation | Reason |
|---|---|---|
| Input stem | 5×5 convolution | Captures local image features |
| Feature stages | Three residual stages | Learns increasingly complex features |
| Channel progression | 16 → 32 → 64 → 128 | Increases feature capacity as resolution decreases |
| Skip connections | Residual connections | Improves gradient flow |
| Final feature block | Dilated convolution | Expands the receptive field |
| Normalization | Batch Normalization | Stabilizes training |
| Activation | SiLU | Smooth nonlinear activation |
| Detection head | 1×1 convolution | Predicts objectness, box coordinates, and classes |

The default model uses a 16-channel base configuration. The model has approximately 1.04 million parameters at this setting.

The output uses a 16×16 detection grid for a 256×256 input image.

### Loss function

The custom detection loss combines three components:

- Focal loss for objectness prediction.
- Generalized IoU and normalized L1 loss for bounding boxes.
- Cross-entropy loss for classification.

The default loss weights are:

```text
Objectness: 1
Bounding box: 5
Classification: 1
```

Each ground-truth object is assigned to the grid cell containing its center. When multiple objects map to the same cell, the larger object is selected. This is a known limitation of the current assignment strategy.

### Training loop

The training loop is written manually rather than using a high-level Trainer wrapper.

It includes:

- Forward propagation.
- Custom loss calculation.
- Backpropagation.
- Gradient clipping.
- AdamW optimization.
- Learning-rate warm-up and cosine scheduling.
- Early stopping.
- Checkpoint saving and resuming.
- CPU/CUDA device selection.
- Reproducibility settings.

Training metrics include loss components, mAP@0.5, mAP@[0.5:0.95], per-class AP, learning rate, and gradient norm.

### Experiment tracking

TensorBoard is the default experiment tracker.

It records training metrics and image samples at each epoch, including augmented training images with ground-truth boxes and validation images with ground-truth and predicted boxes.

W&B support is also included as an optional tracker.

## 6. Training Results

The following results come from an offline synthetic dataset generated using:

```bash
python scripts/make_synthetic_dataset.py --out data_synth --n 150
```

Training command:

```bash
python train.py \
  --coco data_synth/annotations.json \
  --images data_synth/images \
  --run-name synthetic_smoke \
  --epochs 40 \
  --base-channels 16 \
  --batch-size 8 \
  --patience 10
```

<escape>**Dataset:** 150 synthetic images (120 training, 30 validation)  
**Device:** CPU  
**Training duration:** 40 epochs  
**Best validation loss:** 1.4958 at epoch 34  
**Execution time:** Approximately 246 seconds</escape>

### Selected training metrics

| Epoch | Train loss | Validation loss | mAP@0.5 | mAP@[0.5:0.95] |
|---:|---:|---:|---:|---:|
| 1 | 10.144 | 7.495 | 0.000 | 0.000 |
| 5 | 4.332 | 3.589 | 0.234 | 0.045 |
| 10 | 3.365 | 3.633 | 0.397 | 0.103 |
| 20 | 2.318 | 2.084 | 0.603 | 0.256 |
| 30 | 1.867 | 1.686 | 0.849 | 0.375 |
| 34 | 1.642 | 1.496 | 0.883 | 0.402 |
| 40 | 1.638 | 1.496 | 0.852 | 0.393 |

### Per-class AP@0.5

| Category | AP@0.5 |
|---|---:|
| Robot arm | 0.924 |
| Gripper | 0.632 |
| Robot base | 1.000 |

These results demonstrate that the training pipeline can learn from the generated data. They should not be interpreted as real-world robot-arm detection performance.

TensorBoard output is included in `examples/`.

To inspect training:

```bash
tensorboard --logdir runs
```

## 7. Phase 3 — RAG-Based Dataset Auditor

The auditing component is implemented in `llm_auditor.py`, with deterministic analysis functions in `audit_tools.py`.

It combines retrieved dataset evidence with numerical results calculated by Python tools.

### Data ingestion and retrieval

The auditor ingests:

- COCO annotations.
- Dataset statistics.
- Training metrics.
- Training summaries.

The information is divided into smaller chunks and stored in ChromaDB.

The default `HashingEmbedder` provides deterministic lexical embeddings without downloading an additional model. An optional sentence-transformers embedder is available for semantic retrieval.

### Python audit tools

The auditor has access to six custom tools:

| Tool | Purpose |
|---|---|
| `parse_coco_annotations` | Reads and parses COCO annotations |
| `compute_bbox_area_stats` | Calculates bounding-box area statistics |
| `find_small_boxes` | Identifies suspiciously small boxes |
| `analyze_class_imbalance` | Measures category distribution and imbalance |
| `check_annotation_integrity` | Checks annotation consistency |
| `analyze_training_metrics` | Examines training trends and possible overfitting |

The tools perform numerical calculations in Python rather than asking the language model to estimate values.

### Tool-calling workflow

The LLM receives tool definitions and can request Python functions through the Anthropic Messages API.

The implementation:

1. Sends the user question and retrieved evidence to the model.
2. Processes tool-use requests.
3. Executes the requested Python functions.
4. Returns tool results to the model.
5. Produces a final response grounded in the retrieved evidence and calculated results.

The tool-calling loop has a maximum of six steps and handles unknown tools and execution errors.

The audit response separates three elements:

- Retrieved evidence.
- Calculated results.
- LLM explanation.

### Example questions

- Are there suspiciously small bounding boxes?
- Which object categories are underrepresented?
- Are there any annotations outside image boundaries?
- Did the model overfit during training?
- Which epoch produced the best validation loss?
- What is the median bounding-box area for grippers?

### Demonstrated audit scenarios

Three tool-call scenarios are implemented:

1. Small bounding-box detection using `find_small_boxes`.
2. Category imbalance analysis using `analyze_class_imbalance`.
3. Training health analysis using `analyze_training_metrics`.

The tool-calling protocol has been tested using the real Anthropic SDK with a mocked HTTP transport. This verifies request serialization and tool-result handling, but does not constitute a live Claude API run.

### Sample audit results

The offline audit report contains the following results from the synthetic dataset:

| Metric | Result |
|---|---:|
| Total annotations | 418 |
| Robot arm | 150 |
| Robot base | 150 |
| Gripper | 118 |
| Flagged small boxes | 9 |
| Annotation integrity issues | 0 |
| Best validation loss epoch | 34 |
| Best mAP@0.5 epoch | 35 |

The class distribution was assessed as mild/balanced by the implemented imbalance tool.

The offline report is available at:

```text
examples/audit_report_offline.json
```

**LLM limitation:** No live Claude-generated audit answers are included because an Anthropic API key was unavailable during the development run.

## 8. Running the Complete Pipeline

### Phase 1 — Collection and annotation

```bash
python collect_and_annotate.py collect --target 160 --out data/images

python collect_and_annotate.py annotate \
  --images data/images \
  --out data/annotations.json

python collect_and_annotate.py validate \
  --coco data/annotations.json \
  --images data/images
```

### Phase 2 — Training

```bash
python train.py \
  --coco data/annotations.json \
  --images data/images \
  --run-name robot_arm \
  --epochs 40
```

Launch TensorBoard:

```bash
tensorboard --logdir runs
```

### Phase 3 — Dataset auditing

Build the retrieval index:

```bash
python llm_auditor.py \
  --coco data/annotations.json \
  --metrics runs/robot_arm/metrics.jsonl \
  index
```

Generate an offline report:

```bash
python llm_auditor.py \
  --coco data/annotations.json \
  --metrics runs/robot_arm/metrics.jsonl \
  report
```

Run the LLM demo after configuring `ANTHROPIC_API_KEY`:

```bash
python llm_auditor.py \
  --coco data/annotations.json \
  --metrics runs/robot_arm/metrics.jsonl \
  demo
```

The live demo requires working API credentials and network access.

## 9. Testing

The project includes automated tests covering the main components.

Run:

```bash
pytest -q
```

Code quality checks:

```bash
ruff check .
ruff format --check .
```

### Test coverage

The test suite covers:

- COCO schema validation and referential integrity.
- Bounding-box and polygon geometry.
- OpenCV transformations and mask alignment.
- Dataset parsing and image loading.
- CNN forward pass and custom loss.
- NMS and mAP calculations.
- Training, checkpointing, and resuming.
- Reproducibility.
- TensorBoard logging.
- RAG chunking and retrieval.
- Python audit tools.
- Tool-calling behavior.

**Recorded test result:** 100 passed, 1 skipped in the development environment. The skipped test requires a working Chromium installation for the Playwright collector.

## 10. Limitations and Future Improvements

Some parts of the system still need validation with real external data and services.

### Current limitations

- The live Playwright collection has not been completed in the development environment.
- Grounding DINO and SAM inference have not been executed with downloaded model weights.
- Training metrics currently come from synthetic data.
- Live Claude API responses have not been generated.
- W&B tracking has not been exercised in a live run.
- The default hashing embedder is lexical and does not provide the same semantic matching capability as a dense embedding model.
- The detector uses a single prediction cell per object, so collisions can cause missed assignments.
- CUDA execution and CUDA-specific reproducibility have not been verified.

### Future improvements

- Run collection and annotation on a real industrial image dataset.
- Add a human review interface for generated annotations.
- Explore multi-scale detection heads and improved object assignment.
- Compare lexical retrieval with semantic and hybrid retrieval.
- Evaluate training performance on real robot-arm images.
- Add live LLM audit examples and W&B experiment comparisons.
- Add automated CI checks for the full pipeline.

---

## 11. Assignment Deliverables

| Required deliverable | Implementation |
|---|---|
| `collect_and_annotate.py` | Playwright collection, Grounding DINO/SAM annotation, COCO generation |
| `dataset.py` | Custom PyTorch Dataset and OpenCV preprocessing |
| `train.py` | Custom CNN and manual training loop |
| `llm_auditor.py` | RAG pipeline and LLM tool calling |
| `requirements.txt` | Dependency version specifications |
| `README.md` | Setup, architecture, workflow, results, and limitations |

The project also includes supporting modules, test cases, example outputs, and the Streamlit frontend.

**Repository:** https://github.com/Rasika1703/Forge_Sight

