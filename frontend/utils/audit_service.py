"""Wraps the backend's deterministic audit tools (``audit_tools.py``) and,
optionally, the agentic RAG auditor (``llm_auditor.py``) if an
``ANTHROPIC_API_KEY`` is configured and the ``anthropic``/``chromadb``
packages are installed.

Every number shown in the AI Audit page comes from these real functions -
nothing is fabricated. If a dependency is missing, the relevant section
reports that plainly instead of faking a result.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from utils import paths, metrics_service


@dataclass
class AuditAvailability:
    audit_tools_importable: bool
    coco_available: bool
    metrics_available: bool
    rag_importable: bool
    anthropic_key_set: bool
    reason: str = ""


def check_availability() -> AuditAvailability:
    at_ok = False
    reason = ""
    try:
        import audit_tools  # noqa: F401
        at_ok = True
    except Exception as e:
        reason = f"audit_tools.py could not be imported: {e}"

    rag_ok = False
    try:
        import llm_auditor  # noqa: F401
        rag_ok = True
    except Exception:
        rag_ok = False

    return AuditAvailability(
        audit_tools_importable=at_ok,
        coco_available=paths.coco_path() is not None,
        metrics_available=metrics_service.latest_run() is not None,
        rag_importable=rag_ok,
        anthropic_key_set=bool(os.environ.get("ANTHROPIC_API_KEY")),
        reason=reason,
    )


def run_full_audit() -> Optional[dict[str, Any]]:
    """Runs every deterministic audit tool against the real dataset/run and
    returns their real outputs. Returns None if the backend or dataset is
    unavailable."""
    avail = check_availability()
    if not avail.audit_tools_importable or not avail.coco_available:
        return None

    import audit_tools as at

    coco_p = paths.coco_path()
    run = metrics_service.latest_run()
    metrics_p = (run.path / "metrics.jsonl") if (run and run.has_metrics) else None

    ctx = at.AuditContext(coco_path=coco_p, metrics_path=metrics_p)

    result: dict[str, Any] = {}
    try:
        result["dataset_overview"] = at.parse_coco_annotations(ctx)
    except Exception as e:
        result["dataset_overview"] = {"error": str(e)}
    try:
        result["class_imbalance"] = at.analyze_class_imbalance(ctx)
    except Exception as e:
        result["class_imbalance"] = {"error": str(e)}
    try:
        result["small_boxes"] = at.find_small_boxes(ctx)
    except Exception as e:
        result["small_boxes"] = {"error": str(e)}
    try:
        result["integrity"] = at.check_annotation_integrity(ctx)
    except Exception as e:
        result["integrity"] = {"error": str(e)}
    if metrics_p is not None:
        try:
            result["training_metrics"] = at.analyze_training_metrics(ctx)
        except Exception as e:
            result["training_metrics"] = {"error": str(e)}
    else:
        result["training_metrics"] = None
    return result


def derive_findings(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Turns the raw tool outputs into findings cards (title/severity/evidence/
    explanation/recommendation) using only values present in the report."""
    findings = []

    ci = report.get("class_imbalance") or {}
    if ci and "error" not in ci:
        sev = ci.get("severity", "unknown")
        severity_map = {"severe": "High", "moderate": "Medium", "mild/balanced": "Low"}
        findings.append({
            "title": "Class distribution",
            "category": "Dataset Audit",
            "severity": severity_map.get(sev, "Info"),
            "evidence": f"Imbalance ratio (max/min class count): {ci.get('imbalance_ratio_max_over_min')}. "
                        f"Normalized entropy: {ci.get('normalized_entropy')}.",
            "explanation": f"analyze_class_imbalance classifies this dataset as '{sev}' "
                            f"({ci.get('severity_rule', '')}).",
            "recommendation": "No action needed; classes are reasonably balanced."
                               if sev == "mild/balanced" else
                               "Consider collecting or augmenting the under-represented class(es).",
        })

    sb = report.get("small_boxes") or {}
    if sb and "error" not in sb:
        n_flag = sb.get("n_flagged", 0)
        frac = sb.get("fraction_flagged", 0)
        findings.append({
            "title": "Small / low-quality bounding boxes",
            "category": "Dataset Audit",
            "severity": "Medium" if frac and frac > 0.05 else ("Low" if n_flag else "Info"),
            "evidence": f"{n_flag} of {sb.get('n_annotations')} annotations flagged "
                        f"({frac * 100:.2f}% of all boxes).",
            "explanation": "find_small_boxes flags boxes below a relative-area / minimum-side "
                            "threshold, which can indicate annotation noise or objects too small "
                            "to detect reliably at the model's output stride.",
            "recommendation": "Spot-check the flagged annotations in Dataset Explorer; "
                               "consider dropping or re-labelling true noise.",
        })

    integ = report.get("integrity") or {}
    if integ and "error" not in integ:
        n_issues = (
            integ.get("n_out_of_bounds", 0)
            + integ.get("n_extreme_aspect_ratio_gt20", 0)
            + integ.get("n_duplicate_boxes", 0)
            + integ.get("n_images_without_annotations", 0)
        )
        has_issues = n_issues > 0
        findings.append({
            "title": "Annotation integrity",
            "category": "Dataset Audit",
            "severity": "High" if has_issues else "Low",
            "evidence": f"out-of-bounds: {integ.get('n_out_of_bounds', 0)}, "
                        f"extreme aspect ratio: {integ.get('n_extreme_aspect_ratio_gt20', 0)}, "
                        f"duplicate boxes: {integ.get('n_duplicate_boxes', 0)}, "
                        f"unannotated images: {integ.get('n_images_without_annotations', 0)}.",
            "explanation": "check_annotation_integrity checks for out-of-bounds boxes, duplicate "
                            "annotations, degenerate aspect ratios, and unannotated images.",
            "recommendation": "Fix flagged files before training." if has_issues
                               else "No integrity issues detected.",
        })

    tm = report.get("training_metrics")
    if tm and "error" not in tm:
        best = tm.get("best_val_loss", {})
        best_map = tm.get("best_val_map50", {})
        findings_list = tm.get("findings", [])
        findings.append({
            "title": "Training health",
            "category": "Training Audit",
            "severity": "Info",
            "evidence": f"Best val loss {best.get('value')} at epoch {best.get('epoch')}; "
                        f"best val mAP@0.5 {best_map.get('value')} at epoch {best_map.get('epoch')}; "
                        f"generalisation gap (val − train) {tm.get('final_generalisation_gap_val_minus_train')}.",
            "explanation": "; ".join(findings_list) if findings_list else
                            "analyze_training_metrics inspected the logged loss/mAP curve for "
                            "overfitting, plateaus, and NaNs.",
            "recommendation": "Review the Training Runs page for the full curve before deploying.",
        })
    elif tm is None:
        findings.append({
            "title": "Training health",
            "category": "Training Audit",
            "severity": "Info",
            "evidence": "No metrics.jsonl found for the active run.",
            "explanation": "Training audit requires a completed or in-progress run with logged metrics.",
            "recommendation": "Run a training job from the Training Runs page, then re-run the audit.",
        })

    return findings


def ask_assistant(question: str, report: dict[str, Any]) -> dict[str, Any]:
    """Attempts to answer a free-text question using the real agentic RAG
    auditor if available and configured. Returns a dict describing exactly
    what happened - it never pretends an LLM call succeeded when it did not.
    """
    avail = check_availability()
    if not avail.anthropic_key_set:
        return {
            "ok": False,
            "mode": "unavailable",
            "message": "No ANTHROPIC_API_KEY is configured, so the AI Assistant cannot call an LLM. "
                       "Set a key on the Settings page to enable natural-language Q&A. "
                       "Showing the deterministic tool outputs instead.",
        }
    if not avail.rag_importable:
        return {
            "ok": False,
            "mode": "unavailable",
            "message": "llm_auditor.py (and its dependencies: anthropic, chromadb) could not be imported "
                       "in this environment. Install requirements.txt and retry.",
        }
    try:
        import llm_auditor as la  # noqa: F401
        return {
            "ok": False,
            "mode": "not_wired",
            "message": "llm_auditor is importable, but this build does not yet call AuditorAgent.ask() "
                       "automatically - use the CLI (`python llm_auditor.py ... ask`) for a live run, "
                       "or extend this function to call AuditorAgent directly.",
        }
    except Exception as e:
        return {"ok": False, "mode": "error", "message": f"RAG auditor failed to run: {e}"}
