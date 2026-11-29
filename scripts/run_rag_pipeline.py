"""Interactive CLI script to query the Agricultural RAG Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure src is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriculture_slm.rag.pipeline import AgriculturalRAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Query the Offline Agricultural RAG Assistant")
    parser.add_argument(
        "--query",
        type=str,
        default="मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?",
        help="Farmer question in Hindi, Gujarati, Marathi, Roman-script, or English",
    )
    parser.add_argument(
        "--docs-dir",
        type=str,
        default="data/raw/agricultural_documents",
        help="Path to directory containing agricultural PDF/text documents",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of document chunks to retrieve",
    )
    args = parser.parse_args()

    print(f"Loading and indexing documents from: {args.docs_dir}...")
    pipeline = AgriculturalRAGPipeline()
    num_chunks = pipeline.index_documents(args.docs_dir)
    print(f"Successfully indexed {num_chunks} document chunks.")

    print(f"\nProcessing Farmer Question: \"{args.query}\"")
    output = pipeline.answer_query(args.query, top_k=args.top_k)

    print("\n" + "=" * 60)
    print("OUTPUT STRUCTURED RESPONSE (JSON):")
    print("=" * 60)
    print(json.dumps(output.model_dump(), indent=2, ensure_ascii=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
