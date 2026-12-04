# Augle AI Intern Assignment — Automated Curation, Vision Training & LLM Data Auditing

An end-to-end pipeline: **scrape** robot-arm images with Playwright → **auto-label** them zero-shot with Grounding DINO (+ SAM masks) into validated COCO JSON → **train a from-scratch CNN detector** in a hand-written PyTorch loop with experiment tracking → **audit** the dataset and the training run with an agentic RAG system whose LLM calls real Python tools.

> **Read this first — verification status.** The development sandbox had no GPU, no browser binary, no access to Hugging Face / Wikimedia, and no LLM API key. So:
> * ✅ **Executed and verified here:** COCO validation, OpenCV geometry, dataset/DataLoader, the CNN, loss, manual training loop (a real 40-epoch CPU run), checkpoints, TensorBoard logging, the six audit tools, chunking + ChromaDB retrieval, the tool-calling loop (through the *real* Anthropic SDK against a local mock HTTP transport), 100 automated tests.
> * ⚠️ **Implemented but NOT executed here:** the live Playwright scrape, Grounding DINO / SAM inference, live Claude calls, W&B, CUDA, the `sentence-transformers` embedder. Exact commands to run them are below.
> * ⚠️ **The training run and the audit outputs in this README are on a *synthetic* OpenCV-drawn dataset** (`scripts/make_synthetic_dataset.py`), not on scraped images. The mAP numbers prove the pipeline learns; they say **nothing** about real robot-arm images. I have not invented any real-data results.

---

## 1. Problem statement and interpretation

The assignment asks for three linked systems. Interpretations where the PDF is open:

| Ambiguity | Decision |
|---|---|
| "CNN" — which task? | Auto-labels are boxes (and masks), so the CNN is a **single-stage grid object detector** trained with a custom loss. |
| Image source | **Wikimedia Commons** (freely licensed; licence + source page stored per image in `manifest.jsonl`). |
| W&B *or* TensorBoard | **TensorBoard** is the default and is tested; W&B is an optional hook (`--tracker wandb`). |
| Vector store | **ChromaDB** (persistent, cosine). |
| LLM | **Anthropic Messages API** with native tool use. Model via `AUDITOR_MODEL`. |

## 2. Architecture and data flow

```
 Playwright ──► data/images + manifest.jsonl ──► Grounding DINO (+SAM) ──► data/annotations.json (COCO, validated)
 (collect)            (licence, source, sha256)        (annotate)                   │
                                                                                    ▼
                         dataset.py: CocoIndex → letterbox + affine (one matrix) → boxes/masks re-derived from polygons
                                                                                    │
                         train.py: DetectorNet → DetectionLoss → AdamW + warmup/cosine → early stopping → TensorBoard
                                                                                    │  runs/<run>/metrics.jsonl, summary.json
                                                                                    ▼
 llm_auditor.py: COCO + metrics ─► chunks ─► embeddings ─► ChromaDB ─► top-k evidence ─┐
                                     question ─────────────────────────────────────────┤
                                     Claude ◄──► Python tools (audit_tools.py) ◄────────┘
                                     output = [1] retrieved evidence  [2] calculated results  [3] LLM explanation
```

## 3. Folder structure

```
collect_and_annotate.py   Phase 1  Playwright scraper · Grounding DINO/SAM annotator · COCO writer · validator CLI
dataset.py                Phase 1/2 OpenCV preprocessing + geometry + CocoIndex + Dataset/DataLoader
train.py                  Phase 2  custom CNN · training loop · scheduler · early stopping · checkpoints · tracking
detection.py              Phase 2  grid target encoding · loss · decode · NMS · mAP
llm_auditor.py            Phase 3  chunking · embedder · ChromaDB · retriever · tool-calling agent · demo CLI
audit_tools.py            Phase 3  deterministic audit tools + JSON-schema specs (no LLM inside)
coco_utils.py             shared   COCO schema validation, builder, loader
scripts/make_synthetic_dataset.py   offline smoke-test data (clearly labelled synthetic)
tests/                    100 tests          examples/   real logged outputs from the smoke run
requirements.txt  pyproject.toml  .env.example
```
The PDF's mandatory files hold their named responsibility; helper modules exist only to avoid circular imports and keep `train.py`/`llm_auditor.py` readable.

## 4. Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium            # one-off browser download (needed for `collect`)
cp .env.example .env                   # then export the variables you need
```
**External downloads:** Chromium (Playwright); Grounding DINO tiny (~700 MB) and SAM ViT-B (~375 MB) from the Hugging Face Hub on first `annotate`. A GPU is optional (auto-detected) but makes annotation far faster.

**Environment variables:** `ANTHROPIC_API_KEY` (only for `ask`/`demo`), `AUDITOR_MODEL`, `AUDITOR_EMBEDDER` (`hashing`|`st`), `AUGLE_CONTACT` (scraper User-Agent contact), `WANDB_API_KEY`, `AUGLE_COCO/IMAGES/RUNS_DIR`. No key is hard-coded anywhere.

## 5. End-to-end workflow

```bash
# Phase 1
python collect_and_annotate.py collect  --target 160 --out data/images
python collect_and_annotate.py annotate --images data/images --out data/annotations.json
python collect_and_annotate.py validate --coco data/annotations.json --images data/images
# Phase 2
python train.py --coco data/annotations.json --images data/images --run-name robot_arm --epochs 40
tensorboard --logdir runs
# Phase 3
python llm_auditor.py --coco data/annotations.json --metrics runs/robot_arm/metrics.jsonl index
python llm_auditor.py --coco data/annotations.json --metrics runs/robot_arm/metrics.jsonl demo      # needs ANTHROPIC_API_KEY
python llm_auditor.py --coco data/annotations.json --metrics runs/robot_arm/metrics.jsonl report    # no key needed
# Offline smoke test of phases 2-3 without any download:
python scripts/make_synthetic_dataset.py --out data_synth --n 150
```

## 6. Phase 1 — collection, annotation, COCO, preprocessing

**Collection (`collect`).** Headless Chromium drives Commons' server-rendered search pages, opens each file page, parses pixel size / MIME / licence, filters (JPEG/PNG, long side ≥ 1280 px), downloads a ≤1600 px rendition through the browser context, decodes it with OpenCV, de-duplicates by SHA-256, and appends provenance to `manifest.jsonl`. It is resumable, rate-limited (1.5 s), and sends a descriptive User-Agent with your `AUGLE_CONTACT`. HTML parsing is done by pure functions (`parse_search_results`, `parse_file_page`) so it is unit-tested without a browser.

**Auto-labelling (`annotate`).** `GroundingDinoDetector` prompts `"robot arm . gripper . robot base ."`, maps returned phrases back to exactly one class (ambiguous phrases are dropped, not guessed), then SAM turns each box into a mask → polygon. Boxes get per-class NMS, a score threshold and a minimum-area filter. Per-image failures — **corrupt file, invalid dimensions, detector exception, no detections, degenerate/tiny boxes** — are isolated and written to `annotations.report.json`; they never abort the batch. The COCO file is **validated before it is written** and `validate` re-checks schema, geometry, file existence/decodability, and loads it with `pycocotools` as an independent reference.

**COCO format.** `info, licenses, images, annotations, categories`; each annotation has `id, image_id, category_id, bbox[x,y,w,h], area, segmentation[polygons], iscrowd, score`. Checks: required keys/types, unique ids, referential integrity, positive sizes, bbox inside image (±1 px), finite numbers, polygon ≥ 3 vertices, area consistency, optional on-disk image check.

**Preprocessing (`dataset.py`).** Resize = aspect-preserving letterbox; augmentation = random rotation/scale/shear/translation/h-flip about the centre + brightness/contrast/saturation jitter; normalisation with ImageNet mean/std (a statistical convention only — no pretrained weights are used). Geometry is correct by construction:

* Every annotation becomes **polygons** (its segmentation, or the 4 box corners). One 3×3 matrix `M = Letterbox @ Affine` is applied to polygon vertices and, via a single `cv2.warpAffine`, to the image — one interpolation. The **box is re-derived from the transformed polygon**, so boxes and masks cannot disagree.
* **Pixel-centre convention:** COCO coordinates are continuous (pixel *i* spans [i, i+1)); `warpAffine` uses pixel-index space. `to_cv2_matrix` conjugates by a half-pixel shift to avoid a systematic ½-px error under scaling.
* Boxes are clipped; one is dropped if < 25 % remains visible or a side < 2 px.
* Rotation note: for **box-only** annotations a rotated box's axis-aligned hull is looser than the object (a known limit); with SAM polygons it is tight.
* Randomness derives from `(seed, epoch, index)` → bit-reproducible regardless of `num_workers`.

Verified by tests: transformed boxes match the bounding box of the actually-warped pixels within 1–2 px across 8 random affines; polygon-rasterised masks agree with `warpAffine`-warped masks at IoU > 0.95; flip, invertibility, clipping, visibility threshold, corrupt/missing/size-mismatched images, empty targets.

## 7. Phase 2 — model, loss, training

**`DetectorNet`** (from scratch, random init, no pretrained backbone; 1,042,840 params at `base_channels=16`, default 32 is larger):

| Part | Choice | Why |
|---|---|---|
| Stem | 5×5 conv, stride 2 | One larger kernel on the 3-channel input captures local texture cheaply; all later kernels are 3×3. |
| Stages | 3 stages, each opens with a **stride-2 residual block**; channels ×2 per stage (16→32→64→128) | Strided convs learn their downsampling (instead of fixed max-pool); doubling channels as resolution halves keeps per-stage compute roughly constant. |
| Skip connections | Residual blocks (identity or 1×1 projection) | An 18-conv-layer from-scratch net on ~100 images is hard to optimise without them; the skip gives gradients a short path. |
| Last block | **Dilated** (d=2) residual block, stride 1 | Enlarges the receptive field to see whole arms without further downsampling. |
| Normalisation / activation | BatchNorm + **SiLU** | BN stabilises small-batch training; SiLU avoids dead units and trains smoothly. |
| Output stride 16 | 256² input → 16×16 grid | Fine enough for grippers (~30–60 px), coarse enough to be cheap on CPU. |
| Head | 3×3 neck → 1×1 conv → `5 + C` channels | objectness, (x,y) offset, (w,h) fraction, class logits per cell. Objectness bias initialised to ≈1 % prior (focal-loss practice). |

**Loss (`detection.py`).** Focal objectness + (GIoU + normalised L1) box + cross-entropy class, weights 1 / 5 / 1. Focal because ~256 negative cells face a handful of positives; GIoU because plain IoU has zero gradient for disjoint boxes. Each GT is assigned to the cell holding its centre; on collision the larger box wins (**limitation**: no multi-cell assignment).

**Loop (`train.py`).** Manual `zero_grad → forward → loss → backward → clip_grad_norm_ → step`; non-finite loss raises; `AdamW`; **linear warm-up → cosine** `LR scheduler` (per epoch); **`EarlyStopping`** (patience / min-delta, min or max mode); atomic checkpoints (`last.pt`, `best.pt` with model + optimizer + scheduler + early-stop state + config); `--resume`; CPU/CUDA via `--device auto`; seeds for python/numpy/torch/CUDA, deterministic kernels, seeded loader generator. Metrics: all loss components, **mAP@0.5, mAP@[.5:.95], per-class AP** (own implementation, tested on hand-computed cases), LR, grad-norm.

**Tracking.** TensorBoard scalars **and, every epoch**, two image grids: *augmented training samples with GT boxes* and *validation GT (green) vs predictions (red)*. W&B: `--tracker wandb` (not exercised here). `metrics.jsonl` + `summary.json` are what Phase 3 ingests.

### Actual training run (synthetic data, CPU) — `examples/`
`python train.py --coco data_synth/annotations.json --images data_synth/images --run-name synthetic_smoke --epochs 40 --base-channels 16 --batch-size 8 --patience 10` → 120 train / 30 val images, device `cpu`, 40 epochs (early stopping did not trigger), 246 s wall time, best val loss 1.4958 at epoch 34.

| epoch | lr | train loss | val loss | val mAP@0.5 | val mAP@[.5:.95] |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.00e-04 | 10.144 | 7.495 | 0.000 | 0.000 |
| 5 | 1.99e-03 | 4.332 | 3.589 | 0.234 | 0.045 |
| 10 | 1.84e-03 | 3.365 | 3.633 | 0.397 | 0.103 |
| 20 | 1.17e-03 | 2.318 | 2.084 | 0.603 | 0.256 |
| 30 | 4.02e-04 | 1.867 | 1.686 | 0.849 | 0.375 |
| 34 | 1.81e-04 | 1.642 | 1.496 | 0.883 | 0.402 |
| 40 | 2.34e-05 | 1.638 | 1.496 | 0.852 | 0.393 |

Final per-class AP@0.5: robot arm 0.924, gripper 0.632, robot base 1.000. TensorBoard contained 15 scalar tags and 40 steps for each of the two image tags (`examples/tensorboard_contents.txt`). Val loss ≤ train loss here because the train loss is measured on augmented images in train mode. Peak mAP (0.897 at epoch 35) fluctuates ±0.03 on a 30-image val set — treat differences of that size as noise. **Synthetic data: this validates the machinery, not real-world accuracy.**

## 8. Phase 3 — Agentic RAG auditor

* **Ingestion & chunking (`build_chunks`)**: dataset summary; one chunk per category (count + area statistics); annotations grouped 6 images/chunk; per-epoch metrics grouped 5 epochs/chunk; training-run summary. 38 chunks for the smoke run. Each chunk has an id and typed metadata.
* **Embedding & store**: default `HashingEmbedder` (signed feature hashing of uni+bigrams, deterministic, **no download**) into a persistent ChromaDB collection (cosine). Chroma never downloads a model because embeddings are passed explicitly. Optional semantic embedder: `pip install sentence-transformers` and `AUDITOR_EMBEDDER=st` (BAAI/bge-small-en-v1.5).
* **Retrieval**: top-k (default 6) chunks are put in the prompt with ids.
* **Tools (`audit_tools.py`)**: `parse_coco_annotations`, `compute_bbox_area_stats`, `find_small_boxes` (relative area / min side / absolute area / within-class MAD outlier), `analyze_class_imbalance` (ratio, normalised entropy, severity), `check_annotation_integrity`, `analyze_training_metrics` (best epoch, gap, overfitting, plateau, NaN, mAP trend). Pure Python, exact, tested against hand-computed values.
* **Tool calling**: real Messages-API tool use — tool JSON-schemas are sent, `stop_reason == "tool_use"` blocks are executed, `tool_result` blocks (with `is_error`) are returned, loop capped at 6 steps; unknown tools/failures become error results the model sees. Nothing is hard-coded.
* **Separation of evidence / calculation / explanation**: `AuditResult.render()` prints `[1] RETRIEVED EVIDENCE` (verbatim chunks), `[2] CALCULATED RESULTS` (tool name, arguments, JSON output), `[3] LLM EXPLANATION`. The system prompt forces citations (`[chunk_id]`, `(tool_name)`), forbids self-computed numbers, and treats chunk text as data.

**Demo scenarios (`python llm_auditor.py … demo`)** — three distinct tool-call scenarios: (1) small boxes → `find_small_boxes`; (2) class imbalance → `analyze_class_imbalance`; (3) training health → `analyze_training_metrics`. Results are saved to `logs/audit_demo.json`.

**Sample queries:** "Are there suspiciously small boxes? Which classes?" · "How imbalanced are the classes?" · "Did training overfit?" · "Which images have no annotations?" · "What is the median area of grippers?"

### Actual outputs

**(a) Real tool outputs** on the synthetic dataset + real run (`examples/audit_report_offline.json`, produced by `llm_auditor.py report`; this is exactly the data the LLM receives from the tools):
* `analyze_class_imbalance`: 418 annotations — robot arm 150 (35.89 %), robot base 150 (35.89 %), gripper 118 (28.23 %, in 78.67 % of images); ratio 1.271, normalised entropy 0.9945, severity "mild/balanced".
* `find_small_boxes` (defaults): 9 of 418 flagged (2.15 %) — gripper 7, robot arm 2.
* `check_annotation_integrity`: no out-of-bounds, duplicate or extreme-aspect boxes; no unannotated images.
* `analyze_training_metrics`: best val loss epoch 34 (1.49579); best val mAP50 0.89670 at epoch 35; generalisation gap −0.142; findings: "no automatic warning triggered".

**(b) Real retrieval output** (`examples/retrieval_sample.txt`, 38-chunk index). Honest reading: the offline embedder is lexical — "val loss and mAP50 …" correctly returned `metrics_*` chunks, but "gripper annotations area" returned image-group chunks, not the gripper category chunk, and "images with no annotations" returned `dataset_summary` first (correct). Use `AUDITOR_EMBEDDER=st` for semantic matching.

**(c) LLM answers were NOT generated in this environment** (no API key), so this README contains **no** LLM-written audit text. Running `demo` with a key writes real ones to `logs/audit_demo.json`. Without a key the CLI exits with code 2 and `configuration error: ANTHROPIC_API_KEY is not set …` (tested).

**(d) What the tool-calling tests prove** (`tests/test_rag_agent.py`): a scripted model turn requests `find_small_boxes`; the real tool runs on a real COCO file and flags exactly the one 4×5 px box; the next request carries the assistant `tool_use` and the real `tool_result` back; parallel calls, unknown tools, step cap, and the evidence/calc/explanation rendering are asserted. A further test runs the **real `anthropic` SDK** with only the HTTP layer replaced by `httpx.MockTransport`, validating request serialisation and response-type handling. The scripted model is a test double for the *model*, never used in the product path.

## 9. Testing

```bash
pytest -q          # 100 passed, 1 skipped (Chromium scraper test) in the sandbox
ruff check . && ruff format --check .
```
Coverage: COCO validation (14 mutation cases + pycocotools cross-check), dataset parsing and image loading, box/mask transform correctness, area calculations, CNN forward pass, loss (known GIoU, perfect-vs-wrong prediction, empty targets, gradients), NMS, mAP, training loop (end-to-end run, checkpoint round-trip, resume, early stopping, reproducibility across two runs, overfit-one-batch), TensorBoard image/scalar logging, retrieval, tool calling, auditing. The skipped test serves fixture HTML from a local server and runs the real Playwright collector; it runs automatically after `playwright install chromium`.

## 10. Requirement checklist (PDF → evidence)

| PDF requirement | Where | Verified by | Status |
|---|---|---|---|
| P1.1 Playwright, ≥150 hi-res images | `collect_and_annotate.py collect` | parser unit tests; local-server E2E test (skipped: no Chromium) | **Implemented, not run live** |
| P1.2 Foundation-model auto-labels | `GroundingDinoDetector` (+SAM) | `Detector` protocol exercised with a classical-CV stand-in; weights unreachable here | **Implemented, not run with real weights** |
| P1.3 Strict COCO + schema validation before Phase 2 | `coco_utils.py`, `validate`, builder refuses invalid saves | 14 mutation tests, pycocotools cross-load, real 150-image file | **Done, verified** |
| P1.4 OpenCV resize/normalise/affine, boxes+masks correct | `dataset.py` | pixel-level box and mask agreement tests | **Done, verified** |
| Error handling (corrupt, missing, dims, empty) | `CocoIndex`, `annotate_directory` | dedicated tests | **Done, verified** |
| P2.1 Custom Dataset/DataLoader from COCO | `dataset.py` | structure, reproducibility, collate tests | **Done, verified** |
| P2.2 Custom CNN, no pretrained, justified | `train.py` `DetectorNet`, §7 | forward-shape test, real run | **Done, verified** |
| P2.3 Manual loop, custom loss, scheduler, early stopping | `train.py`, `detection.py` | unit tests + 40-epoch run | **Done, verified** (CPU) |
| P2.4 TensorBoard/W&B, curves, augmented images per epoch | `Tracker`, `log_sample_images` | event files read back: 15 scalar tags, 40 image steps | **TensorBoard verified; W&B untested** |
| P3.1 Ingest COCO + metrics, chunk, embed, vector store | `build_chunks`, ChromaDB | retrieval tests, real 38-chunk index | **Done, verified** (lexical embedder) |
| P3.2 NL queries grounded in retrieved chunks | `AuditorAgent.ask` | prompt-content assertions | **Implemented; live LLM answers not run** |
| P3.3 Tool calling + ≥2 scenarios | `audit_tools.py`, `demo` | protocol tests incl. real SDK over mock HTTP | **Loop verified; live Claude run pending a key** |
| Deliverables: 6 named files | repo root | present | **Done** |
| Run on real scraped data, end-to-end demo with logged outputs | — | — | **Not done: environment limits.** Smoke run on synthetic data is logged in `examples/` |

Self-assessment against the weights: data engineering/geometry and training machinery are the strongest, test-backed areas; the LLM tool-calling path is verified at protocol level but not against a live model; real-data results are absent.

## 11. Limitations and next steps

* **PyTorch build:** the sandbox used the conda-forge CPU build of torch 2.5.1; `requirements.txt` pins the identical version from PyPI, which was not itself installed here (disk limits).
* **No real-data results.** The live scrape, Grounding DINO/SAM labelling and training on scraped images were not run here. The parsers target Commons' markup from knowledge, not a live capture; if Commons changes, only `parse_search_results`/`parse_file_page` need updating. Auto-labels are zero-shot and **unreviewed** — prompts like "robot base" are vague, and noisy search results may yield wrong or empty detections (reported, not hidden). Review a sample before trusting metrics.
* Detector: one cell per object (collisions dropped), box-only head (masks are used for geometry/QA, not trained), plain-SiLU CNN with ~1 M params — a baseline, not a state-of-the-art detector.
* Retrieval: the default embedder is lexical (see 8b). Chunks sample the data; dataset-wide numbers always come from tools.
* Reproducibility is verified on CPU (bit-identical losses across two runs); CUDA determinism is configured but untested. `--resume` restores model/optimizer/scheduler/early-stopping but not the shuffle RNG.
* Default `AUDITOR_MODEL=claude-sonnet-5-5` is taken from Anthropic's published model list; override via env if your account differs.
* PEP-8: enforced with ruff at a 120-column limit (`pyproject.toml`), not 79.
* Next: human review UI for auto-labels, multi-scale heads / centre-sampling assignment, hybrid (BM25 + dense) retrieval, W&B run comparison, CI.
