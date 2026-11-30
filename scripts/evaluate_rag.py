"""CLI runner for Agricultural RAG Evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriculture_slm.evaluation.rag_evaluator import RAGEvaluator
from agriculture_slm.rag.pipeline import AgriculturalRAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Evaluate Agricultural RAG Pipeline on Multilingual Benchmark")
    parser.add_argument(
        "--docs-dir",
        default="data/raw/agricultural_documents",
        help="Directory containing source agricultural documents (.pdf, .txt)",
    )
    parser.add_argument(
        "--benchmark",
        default="evaluation/test_sets/rag_eval_benchmark.json",
        help="Path to evaluation benchmark JSON",
    )
    parser.add_argument(
        "--output",
        default="reports/rag_evaluation_report.json",
        help="Path to save evaluation summary JSON",
    )
    args = parser.parse_args()

    print("=================================================================")
    print("🌾 MULTILINGUAL AGRICULTURAL RAG EVALUATION BENCHMARK")
    print("=================================================================")

    pipeline = AgriculturalRAGPipeline()
    print(f"Indexing documents from: {args.docs_dir}...")
    num_chunks = pipeline.index_documents(args.docs_dir)
    print(f"Total chunks indexed: {num_chunks}")

    evaluator = RAGEvaluator(pipeline)
    print(f"Running evaluation against: {args.benchmark}...")
    summary = evaluator.evaluate_benchmark(args.benchmark, output_report_path=args.output)

    print("\n-----------------------------------------------------------------")
    print("📊 OVERALL AGGREGATE METRICS:")
    print("-----------------------------------------------------------------")
    for k, v in summary["overall_metrics"].items():
        if isinstance(v, float):
            print(f"  • {k.replace('_', ' ').title():<32}: {v*100:6.2f}%")
        else:
            print(f"  • {k.replace('_', ' ').title():<32}: {v}")

    print("\n-----------------------------------------------------------------")
    print("🔎 RETRIEVAL RESOLUTION (DOCUMENT VS PASSAGE):")
    print("-----------------------------------------------------------------")
    om = summary["overall_metrics"]
    print(f"  • Document-Level Hit@1: {om.get('document_hit_at_1', 0)*100:6.2f}% | Hit@3: {om.get('document_hit_at_3', 0)*100:6.2f}%")
    print(f"  • Passage-Level  Hit@1: {om.get('passage_hit_at_1', 0)*100:6.2f}% | Hit@3: {om.get('passage_hit_at_3', 0)*100:6.2f}%")

    print("\n-----------------------------------------------------------------")
    print("🌐 BREAKDOWN BY LANGUAGE:")
    print("-----------------------------------------------------------------")
    print(f"{'Language':<10} | {'Total':<6} | {'Abstention Acc':<15} | {'Word Compliance':<16} | {'Hit@1':<8} | {'Hit@3':<8}")
    print("-" * 75)
    for lang, metrics in summary["by_language"].items():
        print(
            f"{lang:<10} | {metrics['total']:<6} | "
            f"{metrics['abstention_accuracy']*100:6.1f}%{' '*7} | "
            f"{metrics['word_limit_compliance']*100:6.1f}%{' '*8} | "
            f"{metrics['hit_at_1']*100:5.1f}%  | "
            f"{metrics['hit_at_3']*100:5.1f}%"
        )
    print("-----------------------------------------------------------------")
    print(f"Detailed evaluation report saved to: {args.output}\n")


if __name__ == "__main__":
    main()
