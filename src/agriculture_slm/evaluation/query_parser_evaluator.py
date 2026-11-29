"""Evaluation pipeline for Task 1: Farmer Query Understanding.

Evaluates RuleBasedQueryParser against real labelled test sets:
- Crop extraction accuracy
- Query category Macro-F1, Precision, and Recall
- Native-script vs Roman-script performance breakdown
- Per-language performance breakdown
- Confusion matrix computation
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from agriculture_slm.query_parser.rule_based_parser import RuleBasedQueryParser
from agriculture_slm.query_parser.taxonomy import VALID_CATEGORIES, map_raw_kcc_to_taxonomy


def _normalize_target_crop(raw_crop: str) -> Optional[str]:
    """Map raw compound KCC crop strings to our canonical lowercase crop key."""
    if not raw_crop or not str(raw_crop).strip():
        return None
    c = str(raw_crop).lower().strip()
    if "wheat" in c or "gehu" in c:
        return "wheat"
    if "paddy" in c or "dhan" in c or "rice" in c:
        return "rice"
    if "cotton" in c or "kapas" in c:
        return "cotton"
    if "gram" in c or "chana" in c or "chick pea" in c or "kabuli" in c:
        return "chickpea"
    if "mustard" in c or "sarson" in c or "rai" in c:
        return "mustard"
    if "potato" in c or "aalu" in c or "aloo" in c:
        return "potato"
    if "tomato" in c or "tamatar" in c:
        return "tomato"
    if "onion" in c or "pyaz" in c or "kanda" in c:
        return "onion"
    if "chilli" in c or "mirch" in c or "capsicum" in c:
        return "chilli"
    if "brinjal" in c or "eggplant" in c or "baingan" in c:
        return "brinjal"
    if "soybean" in c:
        return "soybean"
    if "sugarcane" in c:
        return "sugarcane"
    if "maize" in c or "makka" in c:
        return "maize"
    if "groundnut" in c or "peanut" in c or "mung phalli" in c:
        return "groundnut"
    if "moong" in c:
        return "moong"
    if "urad" in c:
        return "urad"
    if "banana" in c:
        return "banana"
    if "mango" in c:
        return "mango"
    if "okra" in c or "bhindi" in c or "ladysfinger" in c:
        return "okra"
    if "bottelgourd" in c or "bottle gourd" in c or "kaddu" in c:
        return "bottle_gourd"
    if "bajra" in c:
        return "bajra"
    if "garlic" in c:
        return "garlic"
    if "ginger" in c:
        return "ginger"
    if "cumin" in c:
        return "cumin"
    # Fallback first token
    first = c.split()[0].replace("-", "")
    return first if first else None


def calculate_macro_f1(
    y_true: List[str],
    y_pred: List[str],
    classes: List[str],
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Calculate macro-averaged F1 and per-class precision/recall/F1 without external dependencies."""
    per_class: Dict[str, Dict[str, float]] = {}
    f1_list: List[float] = []

    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        support = sum(1 for yt in y_true if yt == cls)
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_list.append(f1)

    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
    return round(macro_f1, 4), per_class


def build_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    classes: List[str],
) -> Dict[str, Dict[str, int]]:
    """Build a nested dictionary confusion matrix [true_label][predicted_label]."""
    matrix: Dict[str, Dict[str, int]] = {c: {c2: 0 for c2 in classes} for c in classes}
    for yt, yp in zip(y_true, y_pred):
        if yt in matrix and yp in matrix[yt]:
            matrix[yt][yp] += 1
    return matrix


class QueryParserEvaluator:
    """Evaluation harness for testing the Task 1 query understanding pipeline."""

    def __init__(self, parser: Optional[RuleBasedQueryParser] = None) -> None:
        self.parser = parser or RuleBasedQueryParser()

    def evaluate_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate parser on a DataFrame containing real labelled KCC queries.

        Args:
            df: DataFrame containing 'cleaned_query', 'crop', 'query_type', 'language', 'script_type'.

        Returns:
            Dictionary containing metrics: accuracy, macro F1, confusion matrix, slice breakdowns.
        """
        total = len(df)
        if total == 0:
            return {"error": "Dataset is empty"}

        crop_matches = 0
        crop_eval_count = 0

        true_categories: List[str] = []
        pred_categories: List[str] = []

        # Slices
        per_script_correct: Counter[str] = Counter()
        per_script_total: Counter[str] = Counter()

        per_lang_correct: Counter[str] = Counter()
        per_lang_total: Counter[str] = Counter()

        for _, row in df.iterrows():
            query_text = str(row.get("cleaned_query", "") or "")
            raw_crop = str(row.get("crop", "") or "")
            raw_qtype = str(row.get("query_type", "") or "")
            raw_qcat = str(row.get("query_category", "") or "")
            lang_label = str(row.get("language", "unknown") or "unknown")
            script_label = str(row.get("script_type", "unknown") or "unknown")

            # Parse query using our rule-based pipeline
            parsed = self.parser.parse(query_text)

            # Ground truth targets
            gold_crop = _normalize_target_crop(raw_crop)
            gold_category = map_raw_kcc_to_taxonomy(raw_qtype, raw_qcat, query_text)

            # Evaluate Crop Extraction (where gold crop exists in real record)
            if gold_crop:
                crop_eval_count += 1
                is_crop_match = (parsed.crop is not None) and (parsed.crop.lower() == gold_crop.lower())
                if is_crop_match:
                    crop_matches += 1

            # Evaluate Category Classification
            true_categories.append(gold_category)
            pred_categories.append(parsed.query_category)

            # Slice performance
            is_cat_match = (parsed.query_category == gold_category)
            per_script_total[script_label] += 1
            if is_cat_match:
                per_script_correct[script_label] += 1

            per_lang_total[lang_label] += 1
            if is_cat_match:
                per_lang_correct[lang_label] += 1

        crop_accuracy = round(crop_matches / max(1, crop_eval_count), 4)

        # Macro F1 across all standard categories present in data
        classes = sorted(list(VALID_CATEGORIES))
        macro_f1, per_class_report = calculate_macro_f1(true_categories, pred_categories, classes)
        confusion_mat = build_confusion_matrix(true_categories, pred_categories, classes)

        # Accuracy overall category
        cat_accuracy = round(sum(1 for yt, yp in zip(true_categories, pred_categories) if yt == yp) / total, 4)

        script_acc = {
            s: round(per_script_correct[s] / per_script_total[s], 4)
            for s in per_script_total
        }
        lang_acc = {
            l: round(per_lang_correct[l] / per_lang_total[l], 4)
            for l in per_lang_total
        }

        return {
            "total_samples": total,
            "crop_eval_count": crop_eval_count,
            "crop_accuracy": crop_accuracy,
            "category_accuracy": cat_accuracy,
            "category_macro_f1": macro_f1,
            "per_class_report": per_class_report,
            "per_script_performance": script_acc,
            "per_language_performance": lang_acc,
            "confusion_matrix": confusion_mat,
        }
