"""Unit and regression tests for Phase 7.8 SLM Query Parser Evaluation Harness.

Verifies:
1. Benchmark sample count validation (100 total, 99 clean crop, 92 clean category).
2. Proper exclusion of contaminated record (KCC_00009538).
3. Proper exclusion of 7 missing intent records.
4. Correct crop normalization and taxonomy mapping.
5. Strict JSON output parsing and failure handling (missing keys, malformed JSON).
6. Confusion matrix and Macro-F1 computation.
7. Prediction-to-record ID matching.
8. Benchmark CSV integrity (original file untouched).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agriculture_slm.evaluation.metrics import (
    compute_slice_metrics,
    normalize_category_prediction,
    normalize_crop_prediction,
    parse_model_prediction,
)
from agriculture_slm.evaluation.model_backends import BasePredictionBackend, PredictionResult
from agriculture_slm.evaluation.query_parser_evaluator import _normalize_target_crop
from agriculture_slm.evaluation.slm_evaluator import BenchmarkRecord, SLMQueryParserEvaluator
from agriculture_slm.query_parser.taxonomy import VALID_CATEGORIES, map_raw_kcc_to_taxonomy

BENCHMARK_CSV = Path("evaluation/test_sets/query_parser_eval_100.csv")


class MockPredictionBackend(BasePredictionBackend):
    """Mock backend for unit testing without loading GPU models."""

    def __init__(self, name: str = "mock_backend", default_crop: str = "wheat", default_cat: str = "disease") -> None:
        super().__init__(name=name)
        self.default_crop = default_crop
        self.default_cat = default_cat

    def predict(self, query_text: str, record_id: str) -> PredictionResult:
        data = {
            "crop": self.default_crop,
            "query_category": self.default_cat,
            "specific_entity": None,
        }
        return PredictionResult(
            record_id=record_id,
            query_text=query_text,
            backend_name=self.name,
            raw_response=json.dumps(data),
            parsed_json=data,
            is_valid_json=True,
            error_reason=None,
            predicted_crop=self.default_crop,
            predicted_category=self.default_cat,
            predicted_entity=None,
        )


class TestSLMEvaluationHarness:
    """Test suite for evaluation protocol, metric calculation, and dataset isolation."""

    def test_original_benchmark_file_exists_and_has_100_rows(self) -> None:
        """Verifies benchmark CSV exists and has exactly 100 rows."""
        assert BENCHMARK_CSV.exists()
        with BENCHMARK_CSV.open("r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            assert len(reader) == 100
            assert "cleaned_query" in reader[0]
            assert "crop" in reader[0]
            assert "query_type" in reader[0]

    def test_evaluator_sample_counts_and_protocol(self) -> None:
        """Verifies exact protocol counts: 100 total, 99 clean crop, 92 clean category."""
        evaluator = SLMQueryParserEvaluator(benchmark_csv_path=BENCHMARK_CSV)
        summary = evaluator.get_protocol_summary()

        assert summary["total_benchmark_records"] == 100
        assert summary["contaminated_records_count"] == 1
        assert summary["missing_intent_records_count"] == 7
        assert summary["primary_crop_eval_count"] == 99
        assert summary["primary_category_eval_count"] == 92
        assert summary["entity_evaluation_status"] == "NOT EVALUATED - NO GOLD ENTITY LABELS"
        assert summary["native_script_evaluation_status"] == "NOT EVALUATED - ZERO NATIVE-SCRIPT RECORDS"

    def test_contaminated_record_excluded_from_primary_metrics(self) -> None:
        """Confirms KCC_00009538 is separated from primary metrics and analyzed individually."""
        evaluator = SLMQueryParserEvaluator(benchmark_csv_path=BENCHMARK_CSV)
        mock_backend = MockPredictionBackend(default_crop="cotton", default_cat="disease")
        results = evaluator.evaluate_backend(mock_backend, dry_run=False)

        assert results["primary_clean_metrics"]["crop_evaluation_support"] == 99
        assert results["primary_clean_metrics"]["category_evaluation_support"] == 92

        contam_analysis = results["contaminated_record_analysis"]
        assert len(contam_analysis) == 1
        assert contam_analysis[0]["record_id"] == "KCC_00009538"
        assert contam_analysis[0]["gold_eval_crop"] == "cotton"

    def test_missing_intent_records_excluded_from_category_f1(self) -> None:
        """Confirms 7 records with empty query_type are excluded from category F1."""
        evaluator = SLMQueryParserEvaluator(benchmark_csv_path=BENCHMARK_CSV)
        missing_recs = [r for r in evaluator.records if not r.has_gold_intent]
        assert len(missing_recs) == 7
        for r in missing_recs:
            assert r.raw_query_type == ""
            assert r.gold_category is None

    def test_crop_normalization(self) -> None:
        """Tests normalization of raw compound KCC crop strings."""
        assert _normalize_target_crop("Paddy Dhan") == "rice"
        assert _normalize_target_crop("Cotton Kapas") == "cotton"
        assert _normalize_target_crop("Wheat") == "wheat"
        assert _normalize_target_crop("Bengal Gram GramChick PeaKabuliChana") == "chickpea"
        assert _normalize_target_crop("Soybean bhat") == "soybean"
        assert _normalize_target_crop("") is None
        assert normalize_crop_prediction(None) is None
        assert normalize_crop_prediction("unknown") is None

    def test_taxonomy_mapping(self) -> None:
        """Tests mapping of raw KCC query_type to standard taxonomy."""
        assert map_raw_kcc_to_taxonomy("Plant Protection", "Fiber Crops", "cotton larva") == "pest"
        assert map_raw_kcc_to_taxonomy("Fertilizer Use and Availability", "Cereals", "urea dose") == "fertilizer"
        assert map_raw_kcc_to_taxonomy("Varieties", "Vegetables", "best tomato seed") == "seed"
        assert map_raw_kcc_to_taxonomy("", "Vegetables", "random query") == "unknown"

    def test_strict_json_parsing_success(self) -> None:
        """Tests parsing of fully valid JSON output."""
        valid_json = '{"crop": "wheat", "query_category": "disease", "specific_entity": "rust"}'
        data, is_valid, err = parse_model_prediction(valid_json)
        assert is_valid is True
        assert err is None
        assert data["crop"] == "wheat"
        assert data["query_category"] == "disease"
        assert data["specific_entity"] == "rust"

    def test_strict_json_parsing_markdown_fence(self) -> None:
        """Tests parsing of markdown codeblock-fenced JSON."""
        fenced_json = '```json\n{"crop": "rice", "query_category": "pest", "specific_entity": null}\n```'
        data, is_valid, err = parse_model_prediction(fenced_json)
        assert is_valid is True
        assert err is None
        assert data["crop"] == "rice"

    def test_strict_json_parsing_missing_required_keys(self) -> None:
        """Tests rejection when required keys are missing."""
        missing_keys_json = '{"crop": "rice"}'
        data, is_valid, err = parse_model_prediction(missing_keys_json)
        assert is_valid is False
        assert "Missing required keys" in str(err)

    def test_strict_json_parsing_malformed_json(self) -> None:
        """Tests rejection of unparseable malformed text."""
        malformed = 'This is not json: {"crop": "rice"'
        data, is_valid, err = parse_model_prediction(malformed)
        assert is_valid is False
        assert "JSONDecodeError" in str(err)

    def test_category_normalization(self) -> None:
        """Tests normalization of category strings."""
        assert normalize_category_prediction("DISEASE") == "disease"
        assert normalize_category_prediction("fertilizer") == "fertilizer"
        assert normalize_category_prediction("non_existent_category") == "unknown"
        assert normalize_category_prediction(None) == "unknown"

    def test_confusion_matrix_and_macro_f1_computation(self) -> None:
        """Tests macro-F1 and confusion matrix calculation on synthetic slice."""
        y_true = ["disease", "disease", "pest", "fertilizer"]
        y_pred = ["disease", "pest", "pest", "fertilizer"]
        classes = ["disease", "fertilizer", "pest"]

        metrics = compute_slice_metrics(y_true, y_pred, classes=classes)
        assert metrics["total_samples"] == 4
        assert metrics["correct_predictions"] == 3
        assert metrics["accuracy"] == 0.75
        assert metrics["macro_f1"] > 0.0

        cm = metrics["confusion_matrix"]
        assert cm["disease"]["disease"] == 1
        assert cm["disease"]["pest"] == 1
        assert cm["pest"]["pest"] == 1
        assert cm["fertilizer"]["fertilizer"] == 1

    def test_prediction_to_record_id_matching(self) -> None:
        """Verifies prediction records align with original benchmark record IDs."""
        evaluator = SLMQueryParserEvaluator(benchmark_csv_path=BENCHMARK_CSV)
        mock_backend = MockPredictionBackend()
        results = evaluator.evaluate_backend(mock_backend, dry_run=False)

        pred_ids = [p["record_id"] for p in results["predictions"]]
        eval_ids = [r.record_id for r in evaluator.records]
        assert pred_ids == eval_ids
        assert len(pred_ids) == 100
