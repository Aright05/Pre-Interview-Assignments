"""Evaluation metrics and strict output parsing for Task 1 SLM benchmarking.

Provides:
- Strict JSON output parsing and validation (no silent fixes).
- Crop and Category normalization functions adhering to project taxonomy.
- Classification accuracy, Macro-F1, per-class report, and confusion matrix.
- Structured metric reporting for primary, missing-label, and contaminated slices.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from agriculture_slm.evaluation.query_parser_evaluator import (
    _normalize_target_crop,
    build_confusion_matrix,
    calculate_macro_f1,
)
from agriculture_slm.query_parser.taxonomy import VALID_CATEGORIES, map_raw_kcc_to_taxonomy

logger = logging.getLogger(__name__)

REQUIRED_PREDICTION_KEYS: Set[str] = {
    "crop",
    "query_category",
    "specific_entity",
}


def parse_model_prediction(raw_response: str) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Strictly parses a raw model generation string into an extraction dictionary.

    Requirements:
    - Must parse as valid JSON.
    - Must be a JSON object (dict).
    - Must strictly contain all three required keys: 'crop', 'query_category', 'specific_entity'.
    - Does NOT silently repair malformed JSON.
    - Does NOT invent missing keys.

    Returns:
        (parsed_dict, is_valid, failure_reason)
    """
    if not raw_response or not str(raw_response).strip():
        return None, False, "Empty or whitespace-only response"

    cleaned = str(raw_response).strip()

    # If output contains markdown json block ```json ... ```, strip the fence only if strictly formed
    if cleaned.startswith("```json") and cleaned.endswith("```"):
        cleaned = cleaned[7:-3].strip()
    elif cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned[3:-3].strip()

    try:
        data = json.loads(cleaned)
    except Exception as e:
        return None, False, f"JSONDecodeError: {str(e)}"

    if not isinstance(data, dict):
        return None, False, f"Output is not a JSON object (type: {type(data).__name__})"

    missing_keys = REQUIRED_PREDICTION_KEYS - set(data.keys())
    if missing_keys:
        return data, False, f"Missing required keys: {sorted(list(missing_keys))}"

    return data, True, None


def normalize_crop_prediction(crop_val: Any) -> Optional[str]:
    """Normalizes predicted crop value to canonical taxonomy key using existing rules."""
    if crop_val is None:
        return None
    s = str(crop_val).strip()
    if not s or s.lower() in {"null", "none", "unknown", "n/a"}:
        return None
    return _normalize_target_crop(s)


def normalize_category_prediction(category_val: Any) -> str:
    """Normalizes predicted category value to standard 12-class taxonomy.

    If missing, empty, or unrecognized, strictly returns 'unknown'.
    """
    if category_val is None:
        return "unknown"
    cat = str(category_val).strip().lower()
    if cat in VALID_CATEGORIES:
        return cat
    return "unknown"


def compute_slice_metrics(
    y_true: List[str],
    y_pred: List[str],
    classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Computes accuracy, macro-F1, per-class report, and confusion matrix for a slice."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} true vs {len(y_pred)} pred")

    total = len(y_true)
    if total == 0:
        return {
            "total_samples": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class_report": {},
            "confusion_matrix": {},
        }

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = round(correct / total, 4)

    target_classes = classes or sorted(list(set(y_true) | set(y_pred)))
    macro_f1, per_class = calculate_macro_f1(y_true, y_pred, target_classes)
    conf_mat = build_confusion_matrix(y_true, y_pred, target_classes)

    return {
        "total_samples": total,
        "correct_predictions": correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_report": per_class,
        "confusion_matrix": conf_mat,
    }
