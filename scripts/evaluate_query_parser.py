"""Task 1 evaluation runner script.

Evaluates the rule-based Query Understanding pipeline on:
1. data/processed/query_parser/test.csv (787 held-out real records)
2. evaluation/test_sets/query_parser_eval_100.csv (100-item benchmark)

Saves detailed JSON metrics into evaluation/results/ and outputs a readable summary.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
from agriculture_slm.evaluation.query_parser_evaluator import QueryParserEvaluator


def main() -> int:
    evaluator = QueryParserEvaluator()

    test_csv = PROJECT_ROOT / "data" / "processed" / "query_parser" / "test.csv"
    eval_100_csv = PROJECT_ROOT / "evaluation" / "test_sets" / "query_parser_eval_100.csv"
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Task 1: Farmer Query Understanding - Real Dataset Evaluation")
    print("=" * 80)

    if test_csv.exists():
        df_test = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
        print(f"\nEvaluating on Held-Out Test Set: {test_csv.name} ({len(df_test):,} records)...")
        test_metrics = evaluator.evaluate_dataframe(df_test)

        out_test_json = results_dir / "query_parser_test_results.json"
        out_test_json.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        print(f"Saved full test metrics to: {out_test_json.relative_to(PROJECT_ROOT)}")

        print("\n--- Key Test Performance Metrics ---")
        print(f"  Total Real Records Evaluated : {test_metrics['total_samples']:,}")
        print(f"  Crop Identification Accuracy : {test_metrics['crop_accuracy'] * 100:.2f}% (over {test_metrics['crop_eval_count']} items with crop labels)")
        print(f"  Query Category Accuracy      : {test_metrics['category_accuracy'] * 100:.2f}%")
        print(f"  Query Category Macro-F1      : {test_metrics['category_macro_f1']:.4f}")

        print("\n--- Per-Script Category Accuracy ---")
        for sc, acc in test_metrics["per_script_performance"].items():
            print(f"  Script '{sc}': {acc * 100:.2f}%")

        print("\n--- Per-Language Category Accuracy ---")
        for lng, acc in test_metrics["per_language_performance"].items():
            print(f"  Language '{lng}': {acc * 100:.2f}%")

        print("\n--- Per-Category Precision, Recall, and F1 ---")
        for cat_name, rep in sorted(test_metrics["per_class_report"].items()):
            if rep["support"] > 0:
                print(f"  {cat_name:<20} | Prec: {rep['precision']:.2f} | Rec: {rep['recall']:.2f} | F1: {rep['f1']:.2f} | Support: {rep['support']}")

    if eval_100_csv.exists():
        df_eval100 = pd.read_csv(eval_100_csv, dtype=str, keep_default_na=False)
        print(f"\nEvaluating on 100-item Benchmark: {eval_100_csv.name}...")
        eval100_metrics = evaluator.evaluate_dataframe(df_eval100)
        out_100_json = results_dir / "query_parser_eval100_results.json"
        out_100_json.write_text(json.dumps(eval100_metrics, indent=2), encoding="utf-8")
        print(f"  Crop Accuracy (100-item): {eval100_metrics['crop_accuracy'] * 100:.2f}%")
        print(f"  Category Macro-F1 (100-item): {eval100_metrics['category_macro_f1']:.4f}")

    print("\n" + "=" * 80)
    print("Evaluation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
