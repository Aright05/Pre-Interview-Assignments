"""Data contracts and schemas for the RAG pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DocumentSourceMetadata(BaseModel):
    """Metadata describing the origin, provenance and publication of an agricultural document."""
    document_id: str = Field(description="Unique identifier for the document source")
    document_title: str = Field(description="Official publication or advisory title")
    organization: str = Field(description="Publishing body, e.g. ICAR, KVK, State Agricultural University")
    source_url_or_ref: str = Field(description="Official URL or bibliographic reference")
    language: str = Field(default="en", description="Primary document language code (en, hi, gu, mr)")
    publication_date: Optional[str] = Field(default=None, description="Official publication date if available")
    collection_date: str = Field(default="2026-11-29", description="Date collected into this repository")
    licence: Optional[str] = Field(default=None, description="Licence or government usage terms")
    page: Optional[int] = Field(default=None, description="1-indexed page number if from a PDF")


class DocumentChunk(BaseModel):
    """An individual indexed passage with complete provenance and metadata."""
    chunk_id: str = Field(description="Unique identifier for the chunk, e.g. doc_id_p1_c0")
    document_id: str = Field(description="Parent document identifier")
    text: str = Field(description="Extracted passage text (normalized)")
    metadata: DocumentSourceMetadata = Field(description="Complete source provenance metadata")
    language: str = Field(default="en", description="Detected language of this chunk")
    word_count: int = Field(default=0, description="Approximate word count of the chunk")
    chunk_index: int = Field(default=0, description="Sequential index within parent page/document")


class SourceCitation(BaseModel):
    """Structured citation presented in the final answer."""
    document_title: str = Field(description="Official source document title")
    organization: str = Field(description="Publishing authority (ICAR, KVK, etc.)")
    page: Optional[int] = Field(default=None, description="Page number where evidence is found")


class RetrievalResult(BaseModel):
    """Scored chunk returned by the retrieval system."""
    chunk: DocumentChunk = Field(description="Retrieved document chunk")
    score: float = Field(description="Retrieval relevance score (BM25 / TF-IDF)")
    rank: int = Field(description="1-indexed rank among returned candidates")
    is_cross_lingual_fallback: bool = Field(default=False, description="Whether this candidate is a cross-lingual fallback")
    matched_query_language: Optional[str] = Field(default=None, description="Detected or matched query language")


class RAGAnswerOutput(BaseModel):
    """Standardized output schema for Task 2 source-grounded answer generation."""
    question: str = Field(description="Original farmer question")
    language: str = Field(description="Language of the question and generated response")
    answer: str = Field(description="Grounded advisory response strictly within 80 words")
    abstained: bool = Field(default=False, description="Whether the system abstained due to insufficient evidence")
    sources: List[SourceCitation] = Field(default_factory=list, description="Citations from retrieved evidence")
    human_help: str = Field(
        default="Contact your nearest Krishi Vigyan Kendra (KVK) or Kisan Call Centre (Toll-Free 1800-180-1551).",
        description="Official human-help routing instructions"
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Generation confidence score")
    word_count: int = Field(default=0, description="Word count of the generated answer")
    retrieved_chunks_count: int = Field(default=0, description="Number of supporting snippets retrieved")
