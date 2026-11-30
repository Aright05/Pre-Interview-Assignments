"""Dedicated CLI script for Agricultural Document Ingestion and Chunking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriculture_slm.rag.document_loader import DocumentLoader
from agriculture_slm.rag.chunker import DocumentChunker


def run_ingestion(
    docs_dir: str | Path = "data/raw/agricultural_documents",
    metadata_csv: str | Path = "data/metadata/data_sources.csv",
    chunk_size: int = 400,
    chunk_overlap: int = 80,
):
    target_dir = Path(docs_dir)
    meta_path = Path(metadata_csv)

    print("=================================================================")
    print("🌾 AGRICULTURAL DOCUMENT INGESTION PIPELINE")
    print("=================================================================")
    print(f"Target documents directory: {target_dir}")
    print(f"Metadata catalog path:      {meta_path}")

    if not target_dir.exists() or not any(target_dir.iterdir()):
        print("\n❌ ERROR: No real documents found in target directory!")
        print(f"Directory {target_dir} is missing or empty.")
        return 0, 0, [], []

    files = sorted([f for f in target_dir.iterdir() if f.is_file()])
    print(f"\nDiscovered {len(files)} raw files in {target_dir}:")
    for f in files:
        print(f"  • {f.name:<55} ({f.stat().st_size:,} bytes)")

    # 1. Load documents page-by-page
    loader = DocumentLoader(metadata_csv_path=meta_path)
    pages = loader.load_directory(target_dir)

    # 2. Audit document loading status
    doc_records = {}
    for p in pages:
        d_id = p.metadata.document_id
        if d_id not in doc_records:
            doc_records[d_id] = {
                "title": p.metadata.document_title,
                "org": p.metadata.organization,
                "lang": p.metadata.language,
                "pages": 0,
                "empty_pages": 0,
                "format": "PDF" if "pdf" in str(p.metadata.source_url_or_ref).lower() else "TXT",
            }
        doc_records[d_id]["pages"] += 1
        if p.is_empty:
            doc_records[d_id]["empty_pages"] += 1

    successful_docs = []
    failed_docs = []

    for d_id, rec in doc_records.items():
        if rec["empty_pages"] == rec["pages"]:
            failed_docs.append({
                "document_id": d_id,
                "title": rec["title"],
                "org": rec["org"],
                "lang": rec["lang"],
                "pages": rec["pages"],
                "reason": "Image-only raster PDF without an extractable text stream (requires OCR)",
            })
        else:
            successful_docs.append({
                "document_id": d_id,
                "title": rec["title"],
                "org": rec["org"],
                "lang": rec["lang"],
                "pages": rec["pages"],
                "text_pages": rec["pages"] - rec["empty_pages"],
            })

    # 3. Text Chunking & Deduplication
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = chunker.chunk_pages(pages, deduplicate=True)

    # 4. Report Results
    print("\n-----------------------------------------------------------------")
    print("📊 INGESTION METRICS SUMMARY")
    print("-----------------------------------------------------------------")
    print(f"  • Total Document Files Checked       : {len(files)}")
    print(f"  • Documents Successfully Loaded     : {len(successful_docs)}")
    print(f"  • Documents Failed to Extract Text   : {len(failed_docs)}")
    print(f"  • Total Chunks Created (Deduplicated): {len(chunks)}")

    print("\n-----------------------------------------------------------------")
    print("📚 SUCCESSFULLY LOADED DOCUMENTS")
    print("-----------------------------------------------------------------")
    print(f"{'#':<3} | {'Document Title':<52} | {'Language':<8} | {'Pages':<5} | {'Organization'}")
    print("-" * 115)
    for idx, doc in enumerate(successful_docs, 1):
        print(f"{idx:<3} | {doc['title'][:52]:<52} | {doc['lang']:<8} | {doc['pages']:<5} | {doc['org']}")

    if failed_docs:
        print("\n-----------------------------------------------------------------")
        print("⚠️ FAILED / UNPROCESSABLE DOCUMENTS")
        print("-----------------------------------------------------------------")
        for fdoc in failed_docs:
            print(f"  • Title : {fdoc['title']}")
            print(f"    Org   : {fdoc['org']} | Lang: {fdoc['lang']}")
            print(f"    Reason: {fdoc['reason']}")

    print("\n=================================================================\n")
    return len(successful_docs), len(chunks), successful_docs, failed_docs


def main():
    parser = argparse.ArgumentParser(description="Ingest and chunk real agricultural documents for RAG")
    parser.add_argument("--docs-dir", default="data/raw/agricultural_documents", help="Path to raw document folder")
    parser.add_argument("--metadata-csv", default="data/metadata/data_sources.csv", help="Path to metadata CSV")
    parser.add_argument("--chunk-size", type=int, default=400, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=80, help="Chunk overlap in characters")
    args = parser.parse_args()

    run_ingestion(
        docs_dir=args.docs_dir,
        metadata_csv=args.metadata_csv,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )


if __name__ == "__main__":
    main()
