"""Text chunking and deduplication for agricultural documents."""

from __future__ import annotations

import hashlib
import re
from typing import List, Set

from agriculture_slm.preprocessing.language_detector import detect_language
from agriculture_slm.rag.document_loader import LoadedPage
from agriculture_slm.rag.schemas import DocumentChunk


class DocumentChunker:
    """Splits agricultural documents into semantically coherent, deduplicated chunks."""

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        min_chunk_length: int = 30,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_length = min_chunk_length

    def _split_into_sentences_or_paragraphs(self, text: str) -> List[str]:
        """Splits text on paragraph boundaries or Indian/Latin sentence terminators."""
        # Paragraphs first
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            return [text.strip()] if text.strip() else []

        units: List[str] = []
        for p in paragraphs:
            # Split on period (not immediately following a digit like '1.', '2.'), danda (।), double danda (॥), exclamation or question mark
            sentences = re.split(r"(?<=[.।॥!?\n])(?<!\b\d\.)\s+", p)
            for s in sentences:
                s_clean = s.strip()
                if s_clean:
                    units.append(s_clean)
        return units

    def _hash_text(self, text: str) -> str:
        """Computes a normalized MD5 hash for exact and whitespace-insensitive deduplication."""
        norm = re.sub(r"\s+", " ", text.lower().strip())
        return hashlib.md5(norm.encode("utf-8")).hexdigest()

    def chunk_page(self, page: LoadedPage) -> List[DocumentChunk]:
        """Chunks a single LoadedPage into indexed passages with full metadata."""
        if page.is_empty or not page.text.strip():
            return []

        text = page.text.strip()
        units = self._split_into_sentences_or_paragraphs(text)
        if not units:
            return []

        raw_chunks: List[str] = []
        current_chunk: List[str] = []
        current_len = 0

        for unit in units:
            unit_len = len(unit)
            if current_len + unit_len > self.chunk_size and current_chunk:
                merged = " ".join(current_chunk).strip()
                if len(merged) >= self.min_chunk_length:
                    raw_chunks.append(merged)

                # Keep overlap from the end of current_chunk
                overlap_units: List[str] = []
                overlap_len = 0
                for u in reversed(current_chunk):
                    if overlap_len + len(u) <= self.chunk_overlap:
                        overlap_units.insert(0, u)
                        overlap_len += len(u)
                    else:
                        break
                current_chunk = overlap_units
                current_len = sum(len(u) for u in current_chunk)

            current_chunk.append(unit)
            current_len += unit_len

        if current_chunk:
            merged = " ".join(current_chunk).strip()
            if len(merged) >= self.min_chunk_length:
                raw_chunks.append(merged)

        # Build DocumentChunk objects
        chunks: List[DocumentChunk] = []
        doc_id = page.metadata.document_id.lower()
        page_num = page.page_number or 1

        for idx, chunk_text in enumerate(raw_chunks):
            chunk_id = f"{doc_id}_p{page_num}_c{idx}"
            words = chunk_text.split()
            res = detect_language(chunk_text[:300])
            det_lang = res.language if hasattr(res, "language") else str(res)
            # If detected as mixed or unknown, inherit the parent document's declared language
            if det_lang in ("unknown", "mixed") and page.metadata.language:
                det_lang = page.metadata.language
            elif det_lang == "unknown":
                det_lang = page.metadata.language

            meta_copy = page.metadata.model_copy()
            meta_copy.page = page_num
            meta_copy.language = det_lang

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=page.metadata.document_id,
                    text=chunk_text,
                    metadata=meta_copy,
                    language=det_lang,
                    word_count=len(words),
                    chunk_index=idx,
                )
            )

        return chunks

    def chunk_pages(
        self,
        pages: List[LoadedPage],
        deduplicate: bool = True,
    ) -> List[DocumentChunk]:
        """Chunks multiple pages and filters out duplicate or repeated passages across documents."""
        all_chunks: List[DocumentChunk] = []
        seen_hashes: Set[str] = set()

        for page in pages:
            page_chunks = self.chunk_page(page)
            for chunk in page_chunks:
                if deduplicate:
                    h = self._hash_text(chunk.text)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                all_chunks.append(chunk)

        return all_chunks
