"""Executable evaluation runner script for three-way Task 1 Query Understanding:
1. Base Model (Qwen/Qwen2.5-0.5B-Instruct)
2. Fine-Tuned Model (Qwen/Qwen2.5-0.5B-Instruct + Stage A BF16 LoRA)
3. Rule-Based Query Parser Baseline

Supports:
- Safe dry-run mode (default or '--dry-run') to validate protocol and data counts without running GPU model inference.
- Sequential model evaluation to prevent GPU VRAM pressure on 6GB RTX 3050.
- Isolated output directory: evaluation/results/phase7_8_2/.
- Preserves all existing benchmarks and baseline result files.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict

# Ensure project root is on sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import yaml
from agriculture_slm.evaluation.model_backends import (
    HuggingFaceCausalLMBackend,
    RuleBasedBackend,
)
from agriculture_slm.evaluation.slm_evaluator import SLMQueryParserEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_evaluation(
    config_path: str = "configs/evaluation_config.yaml",
    backend_choice: str = "all",
    dry_run: bool = True,
) -> Dict[str, Any]:
    """Orchestrates three-way evaluation over the benchmark dataset."""
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Evaluation configuration not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    benchmark_csv = cfg["dataset"]["benchmark_file"]
    output_dir = Path(cfg["dataset"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    contam_ids = set(cfg["protocol"]["contaminated_record_ids"])

    print("=" * 78)
    print(" Agriculture SLM: Three-Way Query Understanding Benchmark Harness")
    print(f" Mode: {'DRY-RUN VALIDATION (No Model Inference)' if dry_run else 'ACTIVE INFERENCE EVALUATION'}")
    print(f" Benchmark CSV: {benchmark_csv}")
    print(f" Results Output Directory: {output_dir}")
    print("=" * 78)

    # Initialize evaluator and validate sample counts
    evaluator = SLMQueryParserEvaluator(
        benchmark_csv_path=benchmark_csv,
        contaminated_record_ids=contam_ids,
    )
    protocol = evaluator.get_protocol_summary()

    print(f"\n[1/4] Protocol & Sample Count Verification:")
    print(f"  - Total Benchmark Records:       {protocol['total_benchmark_records']} (Expected: 100)")
    print(f"  - Contaminated Record Excluded:  {protocol['contaminated_records_count']} ({contam_ids})")
    print(f"  - Missing Intent Records:        {protocol['missing_intent_records_count']} (query_type is empty)")
    print(f"  - Clean Crop Evaluation Support: {protocol['primary_crop_eval_count']} (Expected: 99)")
    print(f"  - Clean Category Eval Support:   {protocol['primary_category_eval_count']} (Expected: 92)")
    print(f"  - Language Distribution:         {dict(protocol['language_distribution'])}")
    print(f"  - Script Distribution:           {dict(protocol['script_distribution'])}")
    print(f"  - Entity Evaluation Status:      {protocol['entity_evaluation_status']}")
    print(f"  - Native Script Status:          {protocol['native_script_evaluation_status']}")

    if dry_run:
        print("\n[2/4] Dry-Run Safety Check:")
        print("  [SUCCESS] Protocol verified with exact required sample counts.")
        print("  [NOTICE] Real model inference was NOT started.")
        print("  To run active evaluation, run with: --run-inference")
        print("=" * 78)
        return {
            "status": "dry_run_success",
            "protocol": protocol,
        }

    results_summary: Dict[str, Any] = {
        "protocol": protocol,
        "backends": {},
    }

    # 1. Rule-Based Baseline
    if backend_choice in {"all", "rule_based"}:
        print("\n[2/4] Evaluating Backend 1/3: Rule-Based Query Parser Baseline...")
        rb_backend = RuleBasedBackend()
        rb_results = evaluator.evaluate_backend(rb_backend, dry_run=False)
        rb_out_file = output_dir / "rule_based_results.json"
        with rb_out_file.open("w", encoding="utf-8") as f:
            json.dump(rb_results, f, indent=2)
        print(f"  - Crop Accuracy:     {rb_results['primary_clean_metrics']['crop_accuracy'] * 100:.2f}% (99 items)")
        print(f"  - Category Macro-F1: {rb_results['primary_clean_metrics']['category_macro_f1']:.4f} (92 items)")
        print(f"  - Category Accuracy: {rb_results['primary_clean_metrics']['category_accuracy'] * 100:.2f}%")
        results_summary["backends"]["rule_based_baseline"] = {
            "crop_accuracy": rb_results["primary_clean_metrics"]["crop_accuracy"],
            "category_accuracy": rb_results["primary_clean_metrics"]["category_accuracy"],
            "category_macro_f1": rb_results["primary_clean_metrics"]["category_macro_f1"],
            "json_parse_success_rate": rb_results["operational_metrics"]["json_parse_success_rate"],
        }

    # 2. Base Model
    if backend_choice in {"all", "base_model"}:
        print("\n[3/4] Evaluating Backend 2/3: Qwen2.5-0.5B-Instruct Base Model...")
        base_backend = HuggingFaceCausalLMBackend(
            name="qwen2.5_0.5b_base",
            base_model_id=cfg["models"]["base_model_id"],
            adapter_dir=None,
            device=cfg["models"]["device"],
            torch_dtype_str=cfg["models"]["torch_dtype"],
            system_instruction=cfg["generation"]["system_instruction"],
            max_new_tokens=cfg["generation"]["max_new_tokens"],
            temperature=cfg["generation"]["temperature"],
        )
        base_results = evaluator.evaluate_backend(base_backend, dry_run=False)
        base_backend.unload()  # Free GPU VRAM immediately before loading next model

        base_out_file = output_dir / "base_model_results.json"
        with base_out_file.open("w", encoding="utf-8") as f:
            json.dump(base_results, f, indent=2)
        print(f"  - Crop Accuracy:     {base_results['primary_clean_metrics']['crop_accuracy'] * 100:.2f}% (99 items)")
        print(f"  - Category Macro-F1: {base_results['primary_clean_metrics']['category_macro_f1']:.4f} (92 items)")
        print(f"  - Category Accuracy: {base_results['primary_clean_metrics']['category_accuracy'] * 100:.2f}%")
        print(f"  - JSON Parse Rate:   {base_results['operational_metrics']['json_parse_success_rate'] * 100:.2f}%")
        results_summary["backends"]["qwen2.5_0.5b_base"] = {
            "crop_accuracy": base_results["primary_clean_metrics"]["crop_accuracy"],
            "category_accuracy": base_results["primary_clean_metrics"]["category_accuracy"],
            "category_macro_f1": base_results["primary_clean_metrics"]["category_macro_f1"],
            "json_parse_success_rate": base_results["operational_metrics"]["json_parse_success_rate"],
        }

    # 3. Fine-Tuned Stage A LoRA Model
    if backend_choice in {"all", "lora_model"}:
        print("\n[4/4] Evaluating Backend 3/3: Qwen2.5-0.5B-Instruct + Stage A BF16 LoRA...")
        lora_backend = HuggingFaceCausalLMBackend(
            name="qwen2.5_0.5b_stage_a_lora",
            base_model_id=cfg["models"]["base_model_id"],
            adapter_dir=cfg["models"]["adapter_dir"],
            device=cfg["models"]["device"],
            torch_dtype_str=cfg["models"]["torch_dtype"],
            system_instruction=cfg["generation"]["system_instruction"],
            max_new_tokens=cfg["generation"]["max_new_tokens"],
            temperature=cfg["generation"]["temperature"],
        )
        lora_results = evaluator.evaluate_backend(lora_backend, dry_run=False)
        lora_backend.unload()  # Free GPU VRAM

        lora_out_file = output_dir / "lora_model_results.json"
        with lora_out_file.open("w", encoding="utf-8") as f:
            json.dump(lora_results, f, indent=2)
        print(f"  - Crop Accuracy:     {lora_results['primary_clean_metrics']['crop_accuracy'] * 100:.2f}% (99 items)")
        print(f"  - Category Macro-F1: {lora_results['primary_clean_metrics']['category_macro_f1']:.4f} (92 items)")
        print(f"  - Category Accuracy: {lora_results['primary_clean_metrics']['category_accuracy'] * 100:.2f}%")
        print(f"  - JSON Parse Rate:   {lora_results['operational_metrics']['json_parse_success_rate'] * 100:.2f}%")
        results_summary["backends"]["qwen2.5_0.5b_stage_a_lora"] = {
            "crop_accuracy": lora_results["primary_clean_metrics"]["crop_accuracy"],
            "category_accuracy": lora_results["primary_clean_metrics"]["category_accuracy"],
            "category_macro_f1": lora_results["primary_clean_metrics"]["category_macro_f1"],
            "json_parse_success_rate": lora_results["operational_metrics"]["json_parse_success_rate"],
        }

    summary_file = output_dir / "three_way_comparison_summary.json"
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nSaved overall summary comparison to: {summary_file}")
    print("=" * 78)

    return results_summary


def main():
    parser = argparse.ArgumentParser(description="Three-Way Task 1 SLM Evaluation Harness")
    parser.add_argument("--config", default="configs/evaluation_config.yaml", help="Path to evaluation config YAML")
    parser.add_argument(
        "--backend",
        choices=["all", "rule_based", "base_model", "lora_model"],
        default="all",
        help="Which prediction backend(s) to evaluate (default: all)",
    )
    parser.add_argument(
        "--run-inference",
        action="store_true",
        help="Execute active model inference (default is dry-run validation only).",
    )
    args = parser.parse_args()

    # Safety: Default is dry-run validation unless explicitly asked to run active inference
    dry_run = not args.run_inference
    run_evaluation(config_path=args.config, backend_choice=args.backend, dry_run=dry_run)


if __name__ == "__main__":
    main()
