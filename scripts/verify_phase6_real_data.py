"""Verification script for Phase 6 Real-Data RAG Ingestion and Querying."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure src is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriculture_slm.rag.document_loader import DocumentLoader
from agriculture_slm.rag.chunker import DocumentChunker
from agriculture_slm.rag.pipeline import AgriculturalRAGPipeline


def run_verification():
    doc_dir = Path("data/raw/agricultural_documents")
    meta_csv = Path("data/metadata/data_sources.csv")
    
    print("=================================================================")
    print("🌾 PHASE 6 REAL-DATA INGESTION & RAG VERIFICATION")
    print("=================================================================")
    
    # 1. Inspect files in data/
    print("\n1. Inspecting actual document files in:", doc_dir)
    files = sorted(list(doc_dir.iterdir()))
    for f in files:
        print(f"   • {f.name} ({f.stat().st_size:,} bytes)")
        
    # 2. Run Document Loader
    loader = DocumentLoader(metadata_csv_path=meta_csv)
    pages = loader.load_directory(doc_dir)
    
    # Track document-level metadata and loading success/failure
    doc_summary = {}
    for p in pages:
        d_id = p.metadata.document_id
        if d_id not in doc_summary:
            doc_summary[d_id] = {
                "title": p.metadata.document_title,
                "org": p.metadata.organization,
                "language": p.metadata.language,
                "pages": 0,
                "empty_pages": 0,
            }
        doc_summary[d_id]["pages"] += 1
        if p.is_empty:
            doc_summary[d_id]["empty_pages"] += 1

    print(f"\n2. Loaded {len(doc_summary)} document sources across {len(pages)} total pages/sections:")
    failed_docs = []
    for d_id, info in doc_summary.items():
        status = "SUCCESS"
        if info["empty_pages"] == info["pages"]:
            status = "FAILED_NO_TEXT (e.g. Scanned Image PDF)"
            failed_docs.append((info["title"], "Scanned image without embedded text layer"))
        print(f"   • [{status}] {info['title']}")
        print(f"     Org: {info['org']} | Lang: {info['language']} | Pages: {info['pages']} (Empty: {info['empty_pages']})")

    # 3. Chunker
    chunker = DocumentChunker(chunk_size=400, chunk_overlap=80)
    chunks = chunker.chunk_pages(pages, deduplicate=True)
    print(f"\n3. Chunking & Deduplication Complete:")
    print(f"   • Total Chunks Created: {len(chunks)}")
    
    # 4. End-to-End Pipeline
    print("\n4. Running RAG Pipeline Ingestion...")
    pipeline = AgriculturalRAGPipeline()
    pipeline.index_documents(doc_dir)
    print(f"   • Indexed {len(pipeline.indexed_chunks)} chunks into BM25 retrieval index.")
    print(f"   • Indexed primary crops: {sorted(list(pipeline.retriever.indexed_crops))}")

    # 5. Manual RAG Query
    test_query = "How can I manage rice leaf blast?"
    print(f"\n5. Executing Verification Query: \"{test_query}\"")
    output = pipeline.answer_query(test_query)
    
    # Show retrieved snippets if any
    raw_results = pipeline.retriever.retrieve(test_query, top_k=3, min_score=0.01)
    print("\n   [Retrieved Document Snippets]:")
    if not raw_results:
        print("   • No relevant candidate snippets found in knowledge base.")
    else:
        for r in raw_results:
            print(f"   • Rank {r.rank} (Score: {r.score:.3f}): {r.chunk.metadata.document_title} (P.{r.chunk.metadata.page})")
            print(f"     \"{r.chunk.text[:120]}...\"")

    print("\n   [Structured JSON Response]:")
    print(json.dumps(output.model_dump(), indent=2, ensure_ascii=False))

    # 6. Verification checks
    word_count = len(output.answer.split())
    is_within_80 = word_count <= 80
    has_human_help = "KVK" in output.human_help and "1800-180-1551" in output.human_help
    is_grounded_abstention = output.abstained is True and len(output.sources) == 0

    print("\n6. Verification Checklist:")
    print(f"   • Within 80 words: {is_within_80} ({word_count} words)")
    print(f"   • Grounded in evidence / Abstains when missing: {is_grounded_abstention}")
    print(f"   • Includes KVK/KCC human-help route: {has_human_help}")

    return {
        "files_count": len(files),
        "doc_count": len(doc_summary),
        "chunks_count": len(chunks),
        "doc_summary": doc_summary,
        "failed_docs": failed_docs,
        "query": test_query,
        "output": output.model_dump(),
        "is_within_80": is_within_80,
        "is_grounded_abstention": is_grounded_abstention,
        "has_human_help": has_human_help,
    }


if __name__ == "__main__":
    run_verification()
