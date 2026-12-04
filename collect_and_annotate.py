"""Phase 1: Playwright image collection, zero-shot auto-labelling, COCO export and validation.

Sub-commands::

    python collect_and_annotate.py collect  --target 160 --out data/images
    python collect_and_annotate.py annotate --images data/images --out data/annotations.json
    python collect_and_annotate.py validate --coco data/annotations.json --images data/images

``collect`` drives a headless Chromium (Playwright) through Wikimedia Commons search pages
and file pages (freely licensed images, with provenance recorded in ``manifest.jsonl``).
``annotate`` runs Grounding DINO (open-vocabulary boxes) and optionally SAM (masks) and writes
a validated COCO file. ``validate`` re-checks any COCO file against the schema and the images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import cv2
import numpy as np

from coco_utils import CocoBuilder, CocoValidationError, validate_coco
from dataset import DataError, read_image

logger = logging.getLogger("collect_and_annotate")

COMMONS = "https://commons.wikimedia.org"
DEFAULT_QUERIES = [
    "industrial robot arm",
    "articulated robot manufacturing",
    "KUKA robot",
    "FANUC robot",
    "ABB industrial robot",
    "robotic arm gripper",
    "SCARA robot",
    "welding robot",
    "palletizing robot",
]
DEFAULT_CLASSES = ["robot arm", "gripper", "robot base"]
USER_AGENT = "AugleAssignmentBot/1.0 ({contact}) playwright"


# =========================================================================== HTML parsing (pure, unit-tested)
class _Capture(HTMLParser):
    """Collect text and hrefs of elements whose tag/class/id match; tracks nesting depth."""

    def __init__(self, tag: str, cls: Optional[str] = None, el_id: Optional[str] = None) -> None:
        super().__init__(convert_charrefs=True)
        self.tag, self.cls, self.el_id = tag, cls, el_id
        self.results: list[dict[str, Any]] = []
        self._stack: list[dict[str, Any]] = []
        self._depth: list[int] = []

    def _match(self, tag: str, attrs: dict[str, Optional[str]]) -> bool:
        if tag != self.tag:
            return False
        if self.cls and self.cls not in (attrs.get("class") or "").split():
            return False
        return not self.el_id or attrs.get("id") == self.el_id

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        a = dict(attrs)
        if self._stack:
            if tag == self.tag:
                self._depth[-1] += 1
            if tag == "a" and a.get("href"):
                self._stack[-1]["hrefs"].append(a["href"])
        elif self._match(tag, a):
            self._stack.append({"attrs": a, "text": [], "hrefs": []})
            self._depth.append(0)

    def handle_endtag(self, tag: str) -> None:
        if self._stack and tag == self.tag:
            if self._depth[-1] == 0:
                done = self._stack.pop()
                self._depth.pop()
                self.results.append(
                    {"attrs": done["attrs"], "text": " ".join("".join(done["text"]).split()), "hrefs": done["hrefs"]}
                )
            else:
                self._depth[-1] -= 1

    def handle_data(self, data: str) -> None:
        if self._stack:
            self._stack[-1]["text"].append(data)


def extract_elements(
    html: str, tag: str, cls: Optional[str] = None, el_id: Optional[str] = None
) -> list[dict[str, Any]]:
    p = _Capture(tag, cls, el_id)
    p.feed(html)
    return p.results


def parse_search_results(html: str, base: str = COMMONS) -> list[str]:
    """Absolute File: page URLs from a Commons full-text search results page."""
    urls: list[str] = []
    for el in extract_elements(html, "div", cls="mw-search-result-heading"):
        for href in el["hrefs"]:
            if href.startswith("/wiki/File:"):
                urls.append(base + href)
                break
    return list(dict.fromkeys(urls))


@dataclass
class FileMeta:
    title: str
    page_url: str
    width: int
    height: int
    mime: str
    license: str


def parse_file_page(html: str, page_url: str) -> Optional[FileMeta]:
    """Extract pixel size, MIME type and licence from a Commons file page (None if not an image page)."""
    full = extract_elements(html, "div", cls="fullImageLink")
    info = " ".join(e["text"] for e in extract_elements(html, "div", cls="fileInfo")) or (
        full[0]["text"] if full else ""
    )
    m = re.search(r"([\d,\.\u202f\u00a0 ]+)\s*[×x]\s*([\d,\.\u202f\u00a0 ]+)\s*pixels", info)
    mime = re.search(r"MIME type:\s*([\w/+.-]+)", info)
    if not (m and mime):
        return None

    def to_int(s: str) -> int:
        return int(re.sub(r"\D", "", s))

    lic = extract_elements(html, "span", cls="licensetpl_short")
    title = urllib.parse.unquote(page_url.split("/wiki/", 1)[-1]).replace("_", " ")
    return FileMeta(
        title, page_url, to_int(m.group(1)), to_int(m.group(2)), mime.group(1), lic[0]["text"] if lic else "unknown"
    )


# =========================================================================== collection (Playwright)
@dataclass
class CollectConfig:
    out_dir: Path = Path("data/images")
    queries: list[str] = field(default_factory=lambda: list(DEFAULT_QUERIES))
    target: int = 160
    min_long_side: int = 1280
    download_width: int = 1600
    results_per_page: int = 50
    max_pages_per_query: int = 6
    delay_s: float = 1.5
    contact: str = os.environ.get("AUGLE_CONTACT", "set AUGLE_CONTACT env var")
    headless: bool = True
    timeout_ms: int = 30_000
    base_url: str = COMMONS  # overridable so tests can point at a local fixture server


def search_url(query: str, offset: int, limit: int, base: str = COMMONS) -> str:
    """Special:Search over the File: namespace (server-rendered HTML, stable markup)."""
    qs = urllib.parse.urlencode({"search": query, "ns6": 1, "fulltext": 1, "limit": limit, "offset": offset})
    return f"{base}/w/index.php?{qs}"


def download_url(meta: FileMeta, width: int, base: str = COMMONS) -> str:
    name = meta.page_url.split("/wiki/File:", 1)[-1]
    return f"{base}/wiki/Special:FilePath/{name}?width={min(width, meta.width)}"


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def collect_images(cfg: CollectConfig) -> list[dict[str, Any]]:
    """Scrape images with a real browser; resumable (existing manifest entries are kept).

    Returns the full manifest. Each image is decoded with OpenCV and de-duplicated by content hash.
    """
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cfg.out_dir.parent / "manifest.jsonl"
    manifest = _load_manifest(manifest_path)
    seen_hash = {m["sha256"] for m in manifest}
    seen_page = {m["source_page"] for m in manifest}
    stats = {"skipped_small": 0, "skipped_mime": 0, "skipped_dup": 0, "failed": 0}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=cfg.headless)
        ctx = browser.new_context(
            user_agent=USER_AGENT.format(contact=cfg.contact), viewport={"width": 1366, "height": 900}
        )
        page = ctx.new_page()
        page.set_default_timeout(cfg.timeout_ms)
        try:
            for query in cfg.queries:
                for p_idx in range(cfg.max_pages_per_query):
                    if len(manifest) >= cfg.target:
                        break
                    url = search_url(query, p_idx * cfg.results_per_page, cfg.results_per_page, cfg.base_url)
                    logger.info("search '%s' page %d", query, p_idx + 1)
                    try:
                        page.goto(url, wait_until="domcontentloaded")
                        links = parse_search_results(page.content(), cfg.base_url)
                    except PlaywrightError as exc:
                        logger.warning("search failed (%s); next query", exc)
                        break
                    if not links:
                        break
                    for link in links:
                        if len(manifest) >= cfg.target:
                            break
                        if link in seen_page:
                            continue
                        seen_page.add(link)
                        time.sleep(cfg.delay_s)
                        try:
                            page.goto(link, wait_until="domcontentloaded")
                            meta = parse_file_page(page.content(), link)
                            if meta is None or meta.mime not in ("image/jpeg", "image/png"):
                                stats["skipped_mime"] += 1
                                continue
                            if max(meta.width, meta.height) < cfg.min_long_side:
                                stats["skipped_small"] += 1
                                continue
                            resp = ctx.request.get(
                                download_url(meta, cfg.download_width, cfg.base_url), timeout=cfg.timeout_ms
                            )
                            if not resp.ok:
                                raise RuntimeError(f"HTTP {resp.status}")
                            body = resp.body()
                        except (PlaywrightError, RuntimeError) as exc:
                            stats["failed"] += 1
                            logger.warning("skip %s: %s", link, exc)
                            continue
                        digest = hashlib.sha256(body).hexdigest()
                        if digest in seen_hash:
                            stats["skipped_dup"] += 1
                            continue
                        arr = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                        if arr is None or min(arr.shape[:2]) < 256:
                            stats["failed"] += 1
                            logger.warning("skip %s: undecodable or tiny image", link)
                            continue
                        fname = f"img_{len(manifest) + 1:04d}.jpg"
                        cv2.imwrite(str(cfg.out_dir / fname), arr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        seen_hash.add(digest)
                        manifest.append(
                            {
                                "file_name": fname,
                                "sha256": digest,
                                "source_page": link,
                                "title": meta.title,
                                "license": meta.license,
                                "original_size": [meta.width, meta.height],
                                "saved_size": [arr.shape[1], arr.shape[0]],
                                "query": query,
                            }
                        )
                        with manifest_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(manifest[-1]) + "\n")
                        logger.info("saved %s (%d/%d) %s", fname, len(manifest), cfg.target, meta.title)
        finally:
            browser.close()
    logger.info("collection finished: %d images; %s", len(manifest), stats)
    if len(manifest) < cfg.target:
        logger.warning("collected %d < target %d: add more --queries or raise --max-pages", len(manifest), cfg.target)
    return manifest


# =========================================================================== detectors
@dataclass
class Detection:
    box_xyxy: tuple[float, float, float, float]
    score: float
    label: str
    mask: Optional[np.ndarray] = None  # bool HxW


class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray, prompts: Sequence[str]) -> list[Detection]: ...


def match_prompt(label: str, prompts: Sequence[str]) -> Optional[str]:
    """Map a Grounding DINO text label back to exactly one prompt (None if ambiguous/unknown)."""
    lab = label.strip().lower()
    if not lab:
        return None
    exact = [p for p in prompts if p.lower() == lab]
    if exact:
        return exact[0]
    cand = [p for p in prompts if p.lower() in lab or lab in p.lower()]
    if len(cand) == 1:
        return cand[0]
    contained = [p for p in cand if p.lower() in lab]
    return max(contained, key=len) if len(contained) == 1 else None


class GroundingDinoDetector:
    """Open-vocabulary detector (Grounding DINO via Hugging Face transformers) with optional SAM masks.

    Needs a one-off download of the weights from the Hugging Face Hub (~700 MB for tiny + base SAM).
    """

    def __init__(
        self,
        dino_id: str = "IDEA-Research/grounding-dino-tiny",
        sam_id: Optional[str] = "facebook/sam-vit-base",
        device: Optional[str] = None,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
    ) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.processor = AutoProcessor.from_pretrained(dino_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(self.device).eval()
        self.sam_model = self.sam_processor = None
        if sam_id:
            from transformers import SamModel, SamProcessor

            self.sam_processor = SamProcessor.from_pretrained(sam_id)
            self.sam_model = SamModel.from_pretrained(sam_id).to(self.device).eval()

    def detect(self, image_bgr: np.ndarray, prompts: Sequence[str]) -> list[Detection]:
        from PIL import Image

        torch = self.torch
        rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        text = " . ".join(p.lower() for p in prompts) + " ."
        inputs = self.processor(images=rgb, text=text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[rgb.size[::-1]],
        )[0]
        dets: list[Detection] = []
        for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"]):
            name = match_prompt(label, prompts)
            if name:
                dets.append(Detection(tuple(box), float(score), name))
            else:
                logger.debug("unmapped label '%s' dropped", label)
        if dets and self.sam_model is not None:
            masks = self._segment(rgb, [d.box_xyxy for d in dets])
            for d, m in zip(dets, masks):
                d.mask = m
        return dets

    def _segment(self, rgb: Any, boxes: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
        torch = self.torch
        inputs = self.sam_processor(rgb, input_boxes=[[list(b) for b in boxes]], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.sam_model(**inputs, multimask_output=False)
        masks = self.sam_processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0]
        return [m[0].numpy().astype(bool) for m in masks]


# =========================================================================== annotation
def mask_to_polygons(mask: np.ndarray, min_area: float = 16.0, epsilon_frac: float = 0.002) -> list[list[float]]:
    """Binary mask -> list of flat COCO polygons (continuous coordinates, pixel centre = i + 0.5)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        approx = cv2.approxPolyDP(c, epsilon_frac * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append((approx.astype(np.float64) + 0.5).ravel().round(2).tolist())
    return polys


def _box_area(b: Sequence[float]) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def class_nms(dets: list[Detection], iou_thr: float = 0.6) -> list[Detection]:
    """Per-class greedy NMS (DINO often emits near-duplicate boxes)."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.score):
        ok = True
        for k in kept:
            if k.label != d.label:
                continue
            ix = max(0.0, min(d.box_xyxy[2], k.box_xyxy[2]) - max(d.box_xyxy[0], k.box_xyxy[0]))
            iy = max(0.0, min(d.box_xyxy[3], k.box_xyxy[3]) - max(d.box_xyxy[1], k.box_xyxy[1]))
            inter = ix * iy
            if inter / (_box_area(d.box_xyxy) + _box_area(k.box_xyxy) - inter + 1e-9) > iou_thr:
                ok = False
                break
        if ok:
            kept.append(d)
    return kept


@dataclass
class AnnotateConfig:
    image_dir: Path = Path("data/images")
    out_json: Path = Path("data/annotations.json")
    classes: list[str] = field(default_factory=lambda: list(DEFAULT_CLASSES))
    min_side_px: int = 256
    min_rel_area: float = 0.001
    min_score: float = 0.30
    keep_empty: bool = False
    nms_iou: float = 0.6


def annotate_directory(
    cfg: AnnotateConfig, detector: Detector, manifest: Optional[dict[str, dict[str, Any]]] = None
) -> dict[str, Any]:
    """Run ``detector`` over every image and write a validated COCO file.

    Failure modes handled per image (never aborting the run): undecodable file, invalid
    dimensions, detector exception, no detections, degenerate/tiny boxes. Every skip and its reason
    is recorded in ``<out>.report.json``.
    """
    builder = CocoBuilder(cfg.classes, "Auto-annotated with open-vocabulary detector (zero-shot); not human verified.")
    files = sorted(p for p in cfg.image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise FileNotFoundError(f"no images found in {cfg.image_dir}")
    skipped: dict[str, list[dict[str, str]]] = {
        "corrupt": [],
        "invalid_dimensions": [],
        "detector_error": [],
        "no_detections": [],
    }
    dropped_boxes = {"low_score": 0, "too_small": 0, "degenerate": 0}

    for path in files:
        try:
            img = read_image(path)
        except DataError as exc:
            skipped["corrupt"].append({"file": path.name, "reason": str(exc)})
            logger.warning("corrupt image skipped: %s", path.name)
            continue
        h, w = img.shape[:2]
        if min(h, w) < cfg.min_side_px:
            skipped["invalid_dimensions"].append({"file": path.name, "reason": f"{w}x{h} < {cfg.min_side_px}px"})
            continue
        try:
            dets = detector.detect(img, cfg.classes)
        except Exception as exc:  # model failure on one image must not kill the batch
            skipped["detector_error"].append({"file": path.name, "reason": f"{type(exc).__name__}: {exc}"})
            logger.exception("detector failed on %s", path.name)
            continue

        clean: list[Detection] = []
        for d in dets:
            if d.score < cfg.min_score:
                dropped_boxes["low_score"] += 1
                continue
            x1, y1, x2, y2 = np.clip(d.box_xyxy, 0, [w, h, w, h])
            if x2 - x1 < 1 or y2 - y1 < 1:
                dropped_boxes["degenerate"] += 1
                continue
            if (x2 - x1) * (y2 - y1) < cfg.min_rel_area * w * h:
                dropped_boxes["too_small"] += 1
                continue
            clean.append(Detection((float(x1), float(y1), float(x2), float(y2)), d.score, d.label, d.mask))
        clean = class_nms(clean, cfg.nms_iou)
        if not clean and not cfg.keep_empty:
            skipped["no_detections"].append({"file": path.name, "reason": "no detection above thresholds"})
            continue

        extra = {k: manifest[path.name][k] for k in ("license", "source_page") if manifest and path.name in manifest}
        iid = builder.add_image(path.name, w, h, **extra)
        for d in clean:
            polys = mask_to_polygons(d.mask) if d.mask is not None else []
            area = float(d.mask.sum()) if (d.mask is not None and polys) else None
            builder.add_annotation(
                iid,
                builder.category_id(d.label),
                (d.box_xyxy[0], d.box_xyxy[1], d.box_xyxy[2] - d.box_xyxy[0], d.box_xyxy[3] - d.box_xyxy[1]),
                segmentation=polys or None,
                area=area,
                score=round(d.score, 4),
            )

    if not builder.images:
        raise RuntimeError(
            "no image produced annotations; lower thresholds or change prompts "
            f"(skipped: { {k: len(v) for k, v in skipped.items()} })"
        )
    builder.save(cfg.out_json, image_root=cfg.image_dir, check_images=True)  # schema + file check before Phase 2
    per_class = {
        c["name"]: sum(1 for a in builder.annotations if a["category_id"] == c["id"]) for c in builder.categories
    }
    report = {
        "n_files_seen": len(files),
        "n_images_annotated": len(builder.images),
        "n_annotations": len(builder.annotations),
        "per_class": per_class,
        "with_masks": sum(1 for a in builder.annotations if a["segmentation"]),
        "skipped": skipped,
        "dropped_boxes": dropped_boxes,
        "config": {k: str(v) for k, v in vars(cfg).items()},
    }
    report_path = cfg.out_json.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "annotated %d/%d images, %d boxes -> %s",
        len(builder.images),
        len(files),
        len(builder.annotations),
        cfg.out_json,
    )
    return report


# =========================================================================== validation
def validate_dataset(coco_path: Path, image_dir: Path) -> dict[str, Any]:
    """Schema + semantic + image-file validation, plus an independent pycocotools load if installed."""
    data = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    rep = validate_coco(data, image_root=image_dir, check_images=True)
    out: dict[str, Any] = {
        **rep.to_dict(),
        "n_images": len(data.get("images", [])),
        "n_annotations": len(data.get("annotations", [])),
    }
    try:
        from pycocotools.coco import COCO

        api = COCO(str(coco_path))
        out["pycocotools_loaded"] = True
        out["pycocotools_n_images"] = len(api.getImgIds())
    except ImportError:
        out["pycocotools_loaded"] = False
    return out


# =========================================================================== CLI
def _load_manifest_by_name(images_dir: Path) -> dict[str, dict[str, Any]]:
    return {m["file_name"]: m for m in _load_manifest(images_dir.parent / "manifest.jsonl")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="scrape images with Playwright")
    c.add_argument("--out", type=Path, default=Path("data/images"))
    c.add_argument("--target", type=int, default=160)
    c.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    c.add_argument("--min-long-side", type=int, default=1280)
    c.add_argument("--max-pages", type=int, default=6)
    c.add_argument("--delay", type=float, default=1.5)
    c.add_argument("--headed", action="store_true")

    a = sub.add_parser("annotate", help="zero-shot annotate and write COCO")
    a.add_argument("--images", type=Path, default=Path("data/images"))
    a.add_argument("--out", type=Path, default=Path("data/annotations.json"))
    a.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    a.add_argument("--dino", default="IDEA-Research/grounding-dino-tiny")
    a.add_argument("--sam", default="facebook/sam-vit-base", help="'' disables masks (boxes only)")
    a.add_argument("--box-threshold", type=float, default=0.30)
    a.add_argument("--text-threshold", type=float, default=0.25)
    a.add_argument("--keep-empty", action="store_true")
    a.add_argument("--device", default=None)

    v = sub.add_parser("validate", help="validate a COCO file against schema and images")
    v.add_argument("--coco", type=Path, default=Path("data/annotations.json"))
    v.add_argument("--images", type=Path, default=Path("data/images"))

    args = p.parse_args(argv)
    try:
        if args.cmd == "collect":
            cfg = CollectConfig(
                out_dir=args.out,
                queries=args.queries,
                target=args.target,
                min_long_side=args.min_long_side,
                max_pages_per_query=args.max_pages,
                delay_s=args.delay,
                headless=not args.headed,
            )
            manifest = collect_images(cfg)
            print(f"collected {len(manifest)} images in {args.out}")
            return 0 if len(manifest) >= args.target else 3
        if args.cmd == "annotate":
            det = GroundingDinoDetector(
                args.dino, args.sam or None, args.device, args.box_threshold, args.text_threshold
            )
            cfg_a = AnnotateConfig(
                args.images, args.out, args.classes, min_score=args.box_threshold, keep_empty=args.keep_empty
            )
            report = annotate_directory(cfg_a, det, _load_manifest_by_name(args.images))
            print(
                json.dumps(
                    {
                        k: report[k]
                        for k in ("n_files_seen", "n_images_annotated", "n_annotations", "per_class", "with_masks")
                    },
                    indent=2,
                )
            )
            return 0
        result = validate_dataset(args.coco, args.images)
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    except (CocoValidationError, FileNotFoundError, RuntimeError, OSError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
