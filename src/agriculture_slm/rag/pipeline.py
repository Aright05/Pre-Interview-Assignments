"""End-to-end Agricultural RAG Pipeline combining Query Understanding, Retrieval, and Grounded Generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from agriculture_slm.query_parser.rule_based_parser import RuleBasedQueryParser
from agriculture_slm.query_parser.schemas import QueryUnderstandingOutput
from agriculture_slm.rag.answer_generator import SourceGroundedAnswerGenerator
from agriculture_slm.rag.chunker import DocumentChunker
from agriculture_slm.rag.document_loader import DocumentLoader
from agriculture_slm.rag.retriever import BaseRetriever, BM25Retriever
from agriculture_slm.rag.schemas import DocumentChunk, RAGAnswerOutput

logger = logging.getLogger(__name__)


class AgriculturalRAGPipeline:
    """Production-grade offline RAG pipeline for multilingual agricultural advisory."""

    def __init__(
        self,
        retriever: Optional[BaseRetriever] = None,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        max_answer_words: int = 80,
        min_relevance_score: float = 0.15,
        metadata_csv_path: Optional[str | Path] = "data/metadata/data_sources.csv",
    ):
        self.metadata_csv_path = Path(metadata_csv_path) if metadata_csv_path else None
        self.loader = DocumentLoader(metadata_csv_path=self.metadata_csv_path)
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.retriever = retriever or BM25Retriever()
        self.query_parser = RuleBasedQueryParser()
        self.answer_generator = SourceGroundedAnswerGenerator(
            max_words=max_answer_words,
            min_retrieval_score=min_relevance_score,
        )
        self.indexed_chunks: List[DocumentChunk] = []

    def index_documents(self, documents_dir: str | Path) -> int:
        """Loads, chunks, deduplicates, and indexes documents from a target directory."""
        dir_path = Path(documents_dir)
        if not dir_path.exists():
            raise FileNotFoundError(f"Documents directory does not exist: {dir_path}")

        pages = self.loader.load_directory(dir_path)
        self.indexed_chunks = self.chunker.chunk_pages(pages, deduplicate=True)
        self.retriever.index_chunks(self.indexed_chunks)
        logger.info(
            "Successfully indexed %d chunks from %d pages in %s",
            len(self.indexed_chunks),
            len(pages),
            dir_path,
        )
        return len(self.indexed_chunks)

    def answer_query(
        self,
        query: str,
        top_k: int = 3,
    ) -> RAGAnswerOutput:
        """Executes full RAG workflow: understanding -> retrieval -> safety -> grounded generation."""
        # 1. Farmer Query Understanding (Phase 5)
        parsed_query: QueryUnderstandingOutput = self.query_parser.parse(query)

        # 2. Knowledge Retrieval (Task 2)
        retrieval_results = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            min_score=self.answer_generator.min_retrieval_score,
            query_understanding=parsed_query,
        )

        # 3. Grounded Answer Synthesis & Verification
        return self.answer_generator.generate_answer(
            question=query,
            retrieval_results=retrieval_results,
            query_understanding=parsed_query,
        )
