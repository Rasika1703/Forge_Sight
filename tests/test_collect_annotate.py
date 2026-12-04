"""Phase 1 tests: HTML parsers, scraper (needs Chromium), annotator robustness, COCO validation.

NOTE: the HTML fixtures reproduce the Commons markup the parsers target (div.mw-search-result-heading,
div.fullImageLink, div.fileInfo, span.licensetpl_short). They were written from knowledge of that
markup, not captured from the live site -- see README "Limitations".
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

import collect_and_annotate as ca

SEARCH_HTML = """
<ul class="mw-search-results">
 <li class="mw-search-result"><div class="mw-search-result-heading"><a href="/wiki/File:KUKA_robot.jpg" title="x">File:KUKA robot.jpg</a></div>
   <div class="searchresult">industrial robot</div></li>
 <li class="mw-search-result"><div class="mw-search-result-heading"><a href="/wiki/Category:Robots">Category</a></div></li>
 <li class="mw-search-result"><div class="mw-search-result-heading"><a href="/wiki/File:Fanuc_%C3%A9.png">File:Fanuc.png</a></div></li>
 <li class="mw-search-result"><div class="mw-search-result-heading"><a href="/wiki/File:KUKA_robot.jpg">dup</a></div></li>
</ul>"""

FILE_HTML = """
<div class="fullImageLink" id="file"><a href="https://upload.wikimedia.org/x/KUKA_robot.jpg"><img src="t.jpg"></a>
 <div class="mw-filepage-resolutioninfo">Size of this preview: 800 × 533 pixels.</div></div>
 <div class="fileInfo">(5,184 × 3,456 pixels, file size: 6.1 MB, MIME type: image/jpeg)</div>
 <span class="licensetpl_short">CC BY-SA 4.0</span>"""


def test_parse_search_results_filters_files_and_dedupes():
    assert ca.parse_search_results(SEARCH_HTML) == [
        "https://commons.wikimedia.org/wiki/File:KUKA_robot.jpg",
        "https://commons.wikimedia.org/wiki/File:Fanuc_%C3%A9.png",
    ]
    assert ca.parse_search_results("<html></html>") == []


def test_parse_file_page_extracts_dimensions_mime_license():
    m = ca.parse_file_page(FILE_HTML, "https://commons.wikimedia.org/wiki/File:KUKA_robot.jpg")
    assert (m.width, m.height, m.mime, m.license) == (5184, 3456, "image/jpeg", "CC BY-SA 4.0")
    assert m.title == "File:KUKA robot.jpg"
    assert ca.parse_file_page("<div>nothing</div>", "u") is None


def test_download_url_never_requests_larger_than_original():
    m = ca.FileMeta("t", "https://commons.wikimedia.org/wiki/File:a.jpg", 1000, 800, "image/jpeg", "x")
    assert ca.download_url(m, 1600).endswith("a.jpg?width=1000")
    assert ca.download_url(m, 600).endswith("?width=600")


def test_nested_divs_do_not_truncate_capture():
    html = '<div class="fileInfo">a <div>inner</div> (1 × 2 pixels, MIME type: image/png)</div>'
    assert "MIME type: image/png" in ca.extract_elements(html, "div", cls="fileInfo")[0]["text"]


# ---- scraper against a local server (needs Chromium: `playwright install chromium`) ---------------
def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            pw.chromium.launch().close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _chromium_available(), reason="Playwright Chromium not installed in this environment")
def test_collect_images_end_to_end_against_local_server(tmp_path):
    rng = np.random.default_rng(0)
    jpgs = {}
    for i in range(3):
        img = rng.integers(0, 255, (900, 1400, 3), dtype=np.uint8)
        jpgs[f"R{i}.jpg"] = cv2.imencode(".jpg", img)[1].tobytes()
    jpgs["R2.jpg"] = jpgs["R0.jpg"]  # duplicate content -> must be de-duplicated

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/w/index.php"):
                body = (
                    "".join(f'<div class="mw-search-result-heading"><a href="/wiki/File:{n}">x</a></div>' for n in jpgs)
                    if "offset=0" in self.path
                    else ""
                )
                self._send(body.encode(), "text/html")
            elif self.path.startswith("/wiki/File:"):
                self._send(
                    '<div class="fullImageLink"><a href="u"></a></div><div class="fileInfo">(1,400 × 900 pixels, file size: 1 MB, MIME type: image/jpeg)</div><span class="licensetpl_short">CC0</span>'.encode(),
                    "text/html",
                )
            elif self.path.startswith("/wiki/Special:FilePath/"):
                self._send(jpgs[self.path.split("/")[-1].split("?")[0]], "image/jpeg")
            else:
                self.send_error(404)

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = ca.CollectConfig(
            out_dir=tmp_path / "images",
            queries=["q"],
            target=10,
            min_long_side=1000,
            delay_s=0,
            max_pages_per_query=2,
            base_url=f"http://127.0.0.1:{srv.server_port}",
        )
        manifest = ca.collect_images(cfg)
    finally:
        srv.shutdown()
    assert len(manifest) == 2 and all((tmp_path / "images" / m["file_name"]).is_file() for m in manifest)
    assert {m["license"] for m in manifest} == {"CC0"}


# ---- annotator ---------------------------------------------------------------------------------
class RectDetector:
    """Classical-CV stand-in for the foundation model: finds saturated blobs by thresholding.

    Real computation on real pixels (not canned answers) so the annotator's geometry, filtering and
    COCO export are exercised; it implements the same ``Detector`` protocol as Grounding DINO.
    """

    def detect(self, image_bgr, prompts):
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        mask = (hsv[..., 1] > 120).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, area = st[i]
            out.append(ca.Detection((float(x), float(y), float(x + w), float(y + h)), 0.9, prompts[0], (lab == i)))
        return out


def _img(tmp, name, blobs, size=(400, 300)):
    img = np.full((size[1], size[0], 3), 90, np.uint8)
    for x, y, w, h in blobs:
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), -1)
    cv2.imwrite(str(tmp / name), img)


def test_annotate_directory_handles_all_failure_modes_and_writes_valid_coco(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    _img(d, "a_ok.jpg", [(50, 60, 120, 80)])
    _img(d, "b_two.jpg", [(20, 20, 100, 60), (250, 150, 90, 100)])
    _img(d, "c_empty.jpg", [])
    _img(d, "d_tiny.jpg", [(10, 10, 4, 4)])
    _img(d, "e_small_img.jpg", [(5, 5, 20, 20)], size=(100, 100))
    (d / "f_corrupt.jpg").write_bytes(b"garbage")
    cfg = ca.AnnotateConfig(d, tmp_path / "ann.json", ["robot arm"], min_rel_area=0.001)
    rep = ca.annotate_directory(cfg, RectDetector())
    assert rep["n_images_annotated"] == 2 and rep["n_annotations"] == 3
    assert [s["file"] for s in rep["skipped"]["corrupt"]] == ["f_corrupt.jpg"]
    assert [s["file"] for s in rep["skipped"]["invalid_dimensions"]] == ["e_small_img.jpg"]
    assert {s["file"] for s in rep["skipped"]["no_detections"]} == {"c_empty.jpg", "d_tiny.jpg"}
    assert rep["dropped_boxes"]["too_small"] == 1
    data = json.loads((tmp_path / "ann.json").read_text())
    ann = data["annotations"][0]
    # tolerance: JPEG chroma bleed widens the thresholded blob by 1-2 px; the annotator stores exactly what the detector gave
    assert (
        np.allclose(ann["bbox"], [50, 60, 120, 80], atol=3)
        and ann["area"] == pytest.approx(120 * 80, rel=0.08)
        and ann["segmentation"]
    )
    assert ca.validate_dataset(tmp_path / "ann.json", d)["ok"]
    assert (tmp_path / "ann.report.json").is_file()


def test_keep_empty_includes_unannotated_images(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    _img(d, "a.jpg", [(50, 60, 120, 80)])
    _img(d, "b.jpg", [])
    rep = ca.annotate_directory(
        ca.AnnotateConfig(d, tmp_path / "o.json", ["robot arm"], keep_empty=True), RectDetector()
    )
    assert rep["n_images_annotated"] == 2 and rep["n_annotations"] == 1


def test_detector_exception_is_isolated_per_image(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    _img(d, "a.jpg", [(50, 60, 120, 80)])
    _img(d, "b.jpg", [(50, 60, 120, 80)])

    class Flaky(RectDetector):
        calls = 0

        def detect(self, img, prompts):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError("CUDA OOM")
            return super().detect(img, prompts)

    rep = ca.annotate_directory(ca.AnnotateConfig(d, tmp_path / "o.json", ["robot arm"]), Flaky())
    assert rep["n_images_annotated"] == 1 and "CUDA OOM" in rep["skipped"]["detector_error"][0]["reason"]


def test_all_failures_raise_and_write_nothing(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    _img(d, "a.jpg", [])
    with pytest.raises(RuntimeError):
        ca.annotate_directory(ca.AnnotateConfig(d, tmp_path / "o.json", ["robot arm"]), RectDetector())
    assert not (tmp_path / "o.json").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        ca.annotate_directory(ca.AnnotateConfig(empty, tmp_path / "o2.json"), RectDetector())


def test_validate_dataset_flags_tampered_json(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    _img(d, "a.jpg", [(50, 60, 120, 80)])
    ca.annotate_directory(ca.AnnotateConfig(d, tmp_path / "o.json", ["robot arm"]), RectDetector())
    doc = json.loads((tmp_path / "o.json").read_text())
    doc["annotations"][0]["bbox"][2] = 9999
    (tmp_path / "o.json").write_text(json.dumps(doc))
    r = ca.validate_dataset(tmp_path / "o.json", d)
    assert not r["ok"] and any("exceeds" in e for e in r["errors"])


def test_match_prompt_rules():
    P = ["robot arm", "gripper", "robot base"]
    assert ca.match_prompt("Robot Arm", P) == "robot arm"
    assert ca.match_prompt("gripper claw", P) == "gripper"
    assert ca.match_prompt("robot", P) is None  # ambiguous: arm vs base
    assert ca.match_prompt("", P) is None and ca.match_prompt("banana", P) is None


def test_mask_to_polygons_roundtrip_area():
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (50, 50), 30, 1, -1)
    polys = ca.mask_to_polygons(m)
    assert len(polys) == 1
    from coco_utils import polygon_area

    assert polygon_area(polys[0]) == pytest.approx(m.sum(), rel=0.05)
    assert ca.mask_to_polygons(np.zeros((10, 10), np.uint8)) == []


def test_class_nms_is_per_class():
    D = ca.Detection
    dets = [D((0, 0, 10, 10), 0.9, "a"), D((1, 1, 11, 11), 0.8, "a"), D((1, 1, 11, 11), 0.7, "b")]
    kept = ca.class_nms(dets, 0.5)
    assert [(k.label, k.score) for k in kept] == [("a", 0.9), ("b", 0.7)]
