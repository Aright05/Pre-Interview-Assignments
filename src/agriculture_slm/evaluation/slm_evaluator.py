"""Core evaluation harness for three-way Task 1 benchmarking:
Base Model vs LoRA Model vs Rule-Based Baseline.

Implements the strict Phase 7.8 protocol:
- Clean primary evaluation set (99 records for crop, 92 for category).
- Explicit exclusion and separate reporting of contaminated record (KCC_00009538).
- Explicit exclusion and separate reporting of 7 records with missing query_type.
- Macro-F1 across active ground truth classes.
- Explicit non-evaluation notices for missing entity labels and native-script queries.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from agriculture_slm.evaluation.metrics import compute_slice_metrics
from agriculture_slm.evaluation.model_backends import BasePredictionBackend, PredictionResult
from agriculture_slm.evaluation.query_parser_evaluator import _normalize_target_crop
from agriculture_slm.query_parser.taxonomy import VALID_CATEGORIES, map_raw_kcc_to_taxonomy

logger = logging.getLogger(__name__)

DEFAULT_CONTAMINATED_IDS: Set[str] = {"KCC_00009538"}


@dataclass
class BenchmarkRecord:
    """Internal representation of a benchmark query record with derived ground truths."""

    record_id: str
    original_query: str
    cleaned_query: str
    raw_crop: str
    raw_query_category: str
    raw_query_type: str
    language: str
    script_type: str

    gold_crop: Optional[str]
    has_gold_intent: bool
    gold_category: Optional[str]
    is_contaminated: bool


class SLMQueryParserEvaluator:
    """Evaluates prediction backends against the protected 100-query benchmark."""

    def __init__(
        self,
        benchmark_csv_path: str | Path = "evaluation/test_sets/query_parser_eval_100.csv",
        contaminated_record_ids: Optional[Set[str]] = None,
    ) -> None:
        self.benchmark_csv_path = Path(benchmark_csv_path)
        self.contaminated_record_ids = contaminated_record_ids or DEFAULT_CONTAMINATED_IDS
        self.records: List[BenchmarkRecord] = self._load_and_validate_benchmark()

    def _load_and_validate_benchmark(self) -> List[BenchmarkRecord]:
        """Loads benchmark CSV, computes gold targets, and strictly validates sample counts."""
        if not self.benchmark_csv_path.exists():
            raise FileNotFoundError(f"Benchmark CSV not found at: {self.benchmark_csv_path}")

        records: List[BenchmarkRecord] = []
        with self.benchmark_csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rec_id = row.get("record_id", "").strip()
                orig_q = row.get("original_query", "").strip()
                clean_q = row.get("cleaned_query", "").strip()
                raw_crop = row.get("crop", "").strip()
                raw_qc = row.get("query_category", "").strip()
                raw_qt = row.get("query_type", "").strip()
                lang = row.get("language", "unknown").strip().lower()
                script = row.get("script_type", "unknown").strip().lower()

                # Derive ground truth targets using existing canonical rules
                gold_crop = _normalize_target_crop(raw_crop)
                has_gold_intent = bool(raw_qt)  # Empty query_type means intent was unlabelled in KCC
                gold_category = map_raw_kcc_to_taxonomy(raw_qt, raw_qc, clean_q) if has_gold_intent else None
                is_contaminated = rec_id in self.contaminated_record_ids

                records.append(
                    BenchmarkRecord(
                        record_id=rec_id,
                        original_query=orig_q,
                        cleaned_query=clean_q,
                        raw_crop=raw_crop,
                        raw_query_category=raw_qc,
                        raw_query_type=raw_qt,
                        language=lang,
                        script_type=script,
                        gold_crop=gold_crop,
                        has_gold_intent=has_gold_intent,
                        gold_category=gold_category,
                        is_contaminated=is_contaminated,
                    )
                )

        # Protocol Count Verification
        total = len(records)
        contaminated = sum(1 for r in records if r.is_contaminated)
        missing_intent = sum(1 for r in records if not r.has_gold_intent)
        primary_crop = sum(1 for r in records if not r.is_contaminated and r.gold_crop is not None)
        primary_cat = sum(1 for r in records if not r.is_contaminated and r.has_gold_intent)

        logger.info(
            f"Loaded {total} benchmark records: "
            f"{contaminated} contaminated, {missing_intent} missing-intent, "
            f"{primary_crop} primary-crop, {primary_cat} primary-category."
        )

        expected_total = 100
        expected_contaminated = 1
        expected_missing_intent = 7
        expected_primary_crop = 99
        expected_primary_cat = 92

        if (
            total != expected_total
            or contaminated != expected_contaminated
            or missing_intent != expected_missing_intent
            or primary_crop != expected_primary_crop
            or primary_cat != expected_primary_cat
        ):
            raise ValueError(
                f"Benchmark sample count mismatch! "
                f"Actual: (total={total}, contam={contaminated}, missing_intent={missing_intent}, "
                f"primary_crop={primary_crop}, primary_cat={primary_cat}) vs "
                f"Expected: (total={expected_total}, contam={expected_contaminated}, missing_intent={expected_missing_intent}, "
                f"primary_crop={expected_primary_crop}, primary_cat={expected_primary_cat})"
            )

        return records

    def get_protocol_summary(self) -> Dict[str, Any]:
        """Returns protocol counts and slice metadata without running model inference."""
        return {
            "total_benchmark_records": len(self.records),
            "contaminated_records_count": sum(1 for r in self.records if r.is_contaminated),
            "missing_intent_records_count": sum(1 for r in self.records if not r.has_gold_intent),
            "primary_crop_eval_count": sum(1 for r in self.records if not r.is_contaminated and r.gold_crop is not None),
            "primary_category_eval_count": sum(1 for r in self.records if not r.is_contaminated and r.has_gold_intent),
            "language_distribution": Counter(r.language for r in self.records),
            "script_distribution": Counter(r.script_type for r in self.records),
            "active_ground_truth_categories": sorted(list({r.gold_category for r in self.records if r.gold_category})),
            "entity_evaluation_status": "NOT EVALUATED - NO GOLD ENTITY LABELS",
            "native_script_evaluation_status": "NOT EVALUATED - ZERO NATIVE-SCRIPT RECORDS",
        }

    def evaluate_backend(
        self,
        backend: BasePredictionBackend,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Runs evaluation over the benchmark using the specified backend.

        If dry_run=True, verifies protocol and backend readiness without calling predict().
        """
        protocol = self.get_protocol_summary()
        if dry_run:
            return {
                "backend_name": backend.name,
                "status": "dry_run_validated",
                "protocol": protocol,
            }

        # Execute predictions over all 100 queries
        logger.info(f"Running predictions on {len(self.records)} queries with backend '{backend.name}'...")
        query_pairs = [(r.record_id, r.cleaned_query) for r in self.records]
        predictions = backend.predict_batch(query_pairs)
        pred_map: Dict[str, PredictionResult] = {p.record_id: p for p in predictions}

        # 1. Operational & JSON Parsing Metrics
        total_queries = len(self.records)
        valid_json_count = sum(1 for p in predictions if p.is_valid_json)
        parse_fail_count = total_queries - valid_json_count
        parse_success_rate = round(valid_json_count / total_queries, 4)
        inference_errors = sum(1 for p in predictions if p.error_reason and "RuntimeGenerationError" in p.error_reason)

        # 2. Primary Clean Set: Crop Accuracy (99 records)
        clean_crop_records = [r for r in self.records if not r.is_contaminated and r.gold_crop is not None]
        crop_y_true: List[str] = [r.gold_crop for r in clean_crop_records]
        crop_y_pred: List[str] = [pred_map[r.record_id].predicted_crop or "none" for r in clean_crop_records]

        crop_matches = sum(1 for yt, yp in zip(crop_y_true, crop_y_pred) if yt.lower() == yp.lower())
        crop_accuracy = round(crop_matches / len(clean_crop_records), 4)

        # 3. Primary Clean Set: Category Accuracy & Macro-F1 (92 records)
        clean_cat_records = [r for r in self.records if not r.is_contaminated and r.has_gold_intent]
        cat_y_true: List[str] = [r.gold_category for r in clean_cat_records]
        cat_y_pred: List[str] = [pred_map[r.record_id].predicted_category for r in clean_cat_records]

        active_classes = sorted(list(set(cat_y_true)))
        cat_slice = compute_slice_metrics(cat_y_true, cat_y_pred, classes=active_classes)

        # 4. Demographic Slices (Clean Category Set)
        lang_metrics: Dict[str, Any] = {}
        for lang_name in sorted(list({r.language for r in clean_cat_records})):
            sub_recs = [r for r in clean_cat_records if r.language == lang_name]
            sub_yt = [r.gold_category for r in sub_recs]
            sub_yp = [pred_map[r.record_id].predicted_category for r in sub_recs]
            sub_res = compute_slice_metrics(sub_yt, sub_yp, classes=active_classes)
            lang_metrics[lang_name] = {
                "support": len(sub_recs),
                "accuracy": sub_res["accuracy"],
                "macro_f1": sub_res["macro_f1"],
            }

        script_metrics: Dict[str, Any] = {}
        for sc_name in sorted(list({r.script_type for r in clean_cat_records})):
            sub_recs = [r for r in clean_cat_records if r.script_type == sc_name]
            sub_yt = [r.gold_category for r in sub_recs]
            sub_yp = [pred_map[r.record_id].predicted_category for r in sub_recs]
            sub_res = compute_slice_metrics(sub_yt, sub_yp, classes=active_classes)
            script_metrics[sc_name] = {
                "support": len(sub_recs),
                "accuracy": sub_res["accuracy"],
                "macro_f1": sub_res["macro_f1"],
            }

        # 5. Contaminated Record Analysis (KCC_00009538)
        contam_recs = [r for r in self.records if r.is_contaminated]
        contam_analysis: List[Dict[str, Any]] = []
        for cr in contam_recs:
            p = pred_map[cr.record_id]
            contam_analysis.append({
                "record_id": cr.record_id,
                "cleaned_query": cr.cleaned_query,
                "gold_eval_crop": cr.gold_crop,
                "gold_eval_category": cr.gold_category,
                "train_leak_crop": "okra (BhindiOkraLadysfinger)",
                "train_leak_category": "fertilizer",
                "predicted_crop": p.predicted_crop,
                "predicted_category": p.predicted_category,
                "raw_response": p.raw_response,
                "matches_eval_crop": bool(p.predicted_crop and p.predicted_crop.lower() == (cr.gold_crop or "").lower()),
                "matches_eval_category": p.predicted_category == cr.gold_category,
                "matches_train_leak_category": p.predicted_category == "fertilizer",
            })

        # 6. Missing-Intent Slice Analysis (7 records)
        missing_recs = [r for r in self.records if not r.has_gold_intent and not r.is_contaminated]
        missing_intent_analysis: List[Dict[str, Any]] = []
        for mr in missing_recs:
            p = pred_map[mr.record_id]
            missing_intent_analysis.append({
                "record_id": mr.record_id,
                "cleaned_query": mr.cleaned_query,
                "gold_crop": mr.gold_crop,
                "predicted_crop": p.predicted_crop,
                "predicted_category": p.predicted_category,
                "raw_response": p.raw_response,
            })

        return {
            "backend_name": backend.name,
            "status": "completed",
            "protocol": protocol,
            "operational_metrics": {
                "total_queries_evaluated": total_queries,
                "json_parse_success_count": valid_json_count,
                "json_parse_failure_count": parse_fail_count,
                "json_parse_success_rate": parse_success_rate,
                "runtime_inference_error_count": inference_errors,
            },
            "primary_clean_metrics": {
                "crop_evaluation_support": len(clean_crop_records),
                "crop_accuracy": crop_accuracy,
                "crop_matches_count": crop_matches,
                "category_evaluation_support": len(clean_cat_records),
                "category_accuracy": cat_slice["accuracy"],
                "category_macro_f1": cat_slice["macro_f1"],
                "category_per_class_report": cat_slice["per_class_report"],
                "category_confusion_matrix": cat_slice["confusion_matrix"],
            },
            "slice_performance": {
                "per_language": lang_metrics,
                "per_script": script_metrics,
                "entity_extraction_evaluation": "NOT EVALUATED - NO GOLD ENTITY LABELS",
                "native_script_evaluation": "NOT EVALUATED - ZERO NATIVE-SCRIPT RECORDS",
            },
            "contaminated_record_analysis": contam_analysis,
            "missing_intent_slice_analysis": {
                "records_count": len(missing_intent_analysis),
                "predicted_category_distribution": Counter(m["predicted_category"] for m in missing_intent_analysis),
                "records": missing_intent_analysis,
            },
            "predictions": [p.to_dict() for p in predictions],
        }
