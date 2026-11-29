"""RAG module for offline source-grounded agricultural advisory."""

from agriculture_slm.rag.answer_generator import SourceGroundedAnswerGenerator
from agriculture_slm.rag.chunker import DocumentChunker
from agriculture_slm.rag.document_loader import DocumentLoader
from agriculture_slm.rag.pipeline import AgriculturalRAGPipeline
from agriculture_slm.rag.retriever import BaseRetriever, BM25Retriever, TFIDFRetriever
from agriculture_slm.rag.safety_guard import SafetyGuard
from agriculture_slm.rag.schemas import (
    DocumentChunk,
    DocumentSourceMetadata,
    RAGAnswerOutput,
    RetrievalResult,
    SourceCitation,
)

__all__ = [
    "AgriculturalRAGPipeline",
    "DocumentLoader",
    "DocumentChunker",
    "BaseRetriever",
    "BM25Retriever",
    "TFIDFRetriever",
    "SafetyGuard",
    "SourceGroundedAnswerGenerator",
    "DocumentSourceMetadata",
    "DocumentChunk",
    "SourceCitation",
    "RetrievalResult",
    "RAGAnswerOutput",
]
