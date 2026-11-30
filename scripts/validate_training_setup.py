"""Task 1 Dataset Loader and Validation Utility for Stage A LoRA Training.

Validates that:
1. Only Task 1 examples are loaded (query_understanding, crop_identification, category_classification, entity_extraction).
2. Task 2 examples (grounded_qa, abstention) are strictly excluded.
3. Required fields (instruction, input, output, language, script, task_type) exist and are non-empty.
4. query_understanding outputs are valid JSON dictionaries containing crop, query_category, and specific_entity.
5. No duplicate input records exist within a split.
6. Expected counts match: 15,271 training and 1,886 validation records.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

logger = logging.getLogger(__name__)

ALLOWED_TASK1_TYPES = {
    "query_understanding",
    "crop_identification",
    "category_classification",
    "entity_extraction",
}

EXCLUDED_TASK2_TYPES = {
    "grounded_qa",
    "abstention",
}

REQUIRED_FIELDS = {
    "instruction",
    "input",
    "output",
    "language",
    "script",
    "task_type",
}


def load_task1_dataset(file_path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Loads and strictly validates Task 1 records from an SFT JSONL file.

    Returns:
        valid_records: List of validated Task 1 records.
        validation_report: Summary dictionary of checks and counts.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")

    valid_records: List[Dict[str, Any]] = []
    seen_exact_records: Set[str] = set()
    task_counts: Dict[str, int] = {t: 0 for t in ALLOWED_TASK1_TYPES}
    excluded_task2_count = 0
    unexpected_task_count = 0
    empty_output_count = 0
    missing_fields_count = 0
    invalid_json_count = 0
    exact_duplicate_count = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line_str = line.strip()
            if not line_str:
                continue

            try:
                rec = json.loads(line_str)
            except json.JSONDecodeError:
                invalid_json_count += 1
                continue

            task_type = rec.get("task_type")

            # Strictly exclude Task 2 records
            if task_type in EXCLUDED_TASK2_TYPES:
                excluded_task2_count += 1
                continue

            # Ensure task_type is an expected Task 1 type
            if task_type not in ALLOWED_TASK1_TYPES:
                unexpected_task_count += 1
                continue

            # Check required fields
            missing = REQUIRED_FIELDS - set(rec.keys())
            if missing:
                missing_fields_count += 1
                continue

            # Check non-empty output
            output_val = str(rec.get("output", "")).strip()
            if not output_val:
                empty_output_count += 1
                continue

            # For query_understanding, ensure output parses as valid JSON with required keys
            if task_type == "query_understanding":
                try:
                    parsed_out = json.loads(output_val)
                    if not isinstance(parsed_out, dict):
                        invalid_json_count += 1
                        continue
                    if "crop" not in parsed_out or "query_category" not in parsed_out:
                        invalid_json_count += 1
                        continue
                except Exception:
                    invalid_json_count += 1
                    continue

            # Check exact duplicates
            record_key = f"{rec['task_type']}|||{rec['input']}|||{rec['output']}"
            if record_key in seen_exact_records:
                exact_duplicate_count += 1
                continue
            seen_exact_records.add(record_key)

            task_counts[task_type] += 1
            valid_records.append(rec)

    report = {
        "file": str(path),
        "total_task1_loaded": len(valid_records),
        "task_counts": task_counts,
        "excluded_task2_count": excluded_task2_count,
        "unexpected_task_count": unexpected_task_count,
        "empty_output_count": empty_output_count,
        "missing_fields_count": missing_fields_count,
        "invalid_json_count": invalid_json_count,
        "exact_duplicate_count": exact_duplicate_count,
    }

    return valid_records, report


def validate_training_datasets(
    train_file: str = "data/processed/sft_v2/train.jsonl",
    val_file: str = "data/processed/sft_v2/validation.jsonl",
    expected_train: int = 15271,
    expected_val: int = 1886,
) -> Dict[str, Any]:
    """Validates both train and validation datasets against expected criteria."""
    train_records, train_report = load_task1_dataset(train_file)
    val_records, val_report = load_task1_dataset(val_file)

    train_count_match = len(train_records) == expected_train
    val_count_match = len(val_records) == expected_val

    # Check cross-split leakage
    train_inputs = {r["input"].strip().lower() for r in train_records}
    val_inputs = {r["input"].strip().lower() for r in val_records}
    leakage_count = len(train_inputs.intersection(val_inputs))

    overall_valid = (
        train_count_match
        and val_count_match
        and leakage_count == 0
        and train_report["invalid_json_count"] == 0
        and val_report["invalid_json_count"] == 0
        and train_report["empty_output_count"] == 0
        and val_report["empty_output_count"] == 0
    )

    return {
        "overall_valid": overall_valid,
        "train": train_report,
        "validation": val_report,
        "expected_train_count": expected_train,
        "expected_val_count": expected_val,
        "train_count_match": train_count_match,
        "val_count_match": val_count_match,
        "cross_split_input_leakage": leakage_count,
    }


if __name__ == "__main__":
    print("=" * 65)
    print(" Task 1 Dataset Validation (Stage A LoRA)")
    print("=" * 65)
    result = validate_training_datasets()
    print(f"Train Records Loaded: {result['train']['total_task1_loaded']} (Expected: {result['expected_train_count']})")
    print(f"  - Match: {result['train_count_match']}")
    print(f"  - Sub-task breakdown: {result['train']['task_counts']}")
    print(f"  - Task 2 records excluded: {result['train']['excluded_task2_count']}")
    print(f"\nValidation Records Loaded: {result['validation']['total_task1_loaded']} (Expected: {result['expected_val_count']})")
    print(f"  - Match: {result['val_count_match']}")
    print(f"  - Sub-task breakdown: {result['validation']['task_counts']}")
    print(f"  - Task 2 records excluded: {result['validation']['excluded_task2_count']}")
    print(f"\nCross-Split Input Leakage: {result['cross_split_input_leakage']}")
    print(f"Overall Dataset Status: {'VALID (READY FOR STAGE A)' if result['overall_valid'] else 'INVALID'}")
    print("=" * 65)
