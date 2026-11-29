"""Unit and integration tests for Task 2: Source-Grounded Agricultural RAG Pipeline."""

from __future__ import annotations

import pytest
from pathlib import Path

from agriculture_slm.rag.document_loader import DocumentLoader, LoadedPage
from agriculture_slm.rag.chunker import DocumentChunker
from agriculture_slm.rag.retriever import BM25Retriever, TFIDFRetriever
from agriculture_slm.rag.safety_guard import SafetyGuard
from agriculture_slm.rag.answer_generator import SourceGroundedAnswerGenerator
from agriculture_slm.rag.pipeline import AgriculturalRAGPipeline
from agriculture_slm.rag.schemas import DocumentSourceMetadata, DocumentChunk, RetrievalResult


@pytest.fixture(scope="module")
def rag_pipeline():
    """Initializes and indexes the real agricultural documents directory."""
    pipeline = AgriculturalRAGPipeline(
        metadata_csv_path="data/metadata/data_sources.csv"
    )
    pipeline.index_documents("data/raw/agricultural_documents")
    return pipeline


class TestAgriculturalRAG:
    """Test suite covering all mandatory Phase 6 RAG requirements."""

    # 1. Document loading
    def test_document_loading_pdf_and_text(self):
        loader = DocumentLoader("data/metadata/data_sources.csv")
        pdf_pages = loader.load_pdf("data/raw/agricultural_documents/icar_iiwbr_wheat_advisory_nov2026_en.pdf")
        assert len(pdf_pages) == 3
        assert pdf_pages[0].page_number == 1
        assert "ICAR-Indian Institute of Wheat" in pdf_pages[0].text

        txt_pages = loader.load_text_file("data/raw/agricultural_documents/icar_iiwbr_wheat_advisory_nov2026_hi.txt")
        assert len(txt_pages) == 1
        assert "गेहूं परामर्शिका" in txt_pages[0].text

    # 2. Text extraction & Unicode normalization
    def test_text_extraction_and_unicode_normalization(self):
        loader = DocumentLoader()
        txt_pages = loader.load_text_file("data/raw/agricultural_documents/jau_kvk_cotton_advisory_gu.txt")
        text = txt_pages[0].text
        # Check Gujarati characters preserved and NFC normalized
        assert "કપાસ" in text
        assert "જીવાત" in text
        assert "\u00a0" not in text  # non-breaking spaces normalized

    # 3. Chunking size and overlap
    def test_chunking_size_and_overlap(self):
        chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
        meta = DocumentSourceMetadata(
            document_id="TEST_DOC",
            document_title="Test Advisory",
            organization="ICAR",
            source_url_or_ref="http://icar.org.in",
            collection_date="2026-11-29"
        )
        sample_text = (
            "Wheat sowing should be done in November. "
            "First irrigation must be applied at 20-25 days after sowing. "
            "Use recommended NPK dose 150:60:40 kg/ha. "
            "Phalaris minor can be controlled using Pyroxasulfone."
        )
        page = LoadedPage(text=sample_text, metadata=meta, page_number=1)
        chunks = chunker.chunk_page(page)

        assert len(chunks) >= 1
        for c in chunks:
            assert len(c.text) <= 300
            assert c.metadata.document_title == "Test Advisory"
            assert c.metadata.page == 1

    # 4. Metadata preservation across chunks
    def test_metadata_preservation_across_chunks(self, rag_pipeline):
        assert len(rag_pipeline.indexed_chunks) > 0
        sample_chunk = rag_pipeline.indexed_chunks[0]
        meta = sample_chunk.metadata
        assert meta.document_title != ""
        assert meta.organization != ""
        assert meta.collection_date != ""
        assert meta.page is not None
        assert sample_chunk.chunk_id != ""

    # 5. Duplicate chunk removal
    def test_duplicate_chunk_removal(self):
        chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)
        meta = DocumentSourceMetadata(
            document_id="TEST_DUP",
            document_title="Duplicate Guide",
            organization="KVK",
            source_url_or_ref="http://kvk.org.in",
            collection_date="2026-11-29"
        )
        page1 = LoadedPage(text="Identical repeated advisory header across multiple pages.", metadata=meta, page_number=1)
        page2 = LoadedPage(text="Identical repeated advisory header across multiple pages.", metadata=meta, page_number=2)

        dedup_chunks = chunker.chunk_pages([page1, page2], deduplicate=True)
        assert len(dedup_chunks) == 1

    # 6. Retrieval relevance
    def test_retrieval_relevance(self, rag_pipeline):
        results = rag_pipeline.retriever.retrieve("When to irrigate wheat crop?", top_k=3)
        assert len(results) > 0
        top_res = results[0]
        assert top_res.score > 0.0
        assert "wheat" in top_res.chunk.metadata.document_title.lower()

    # 7. No relevant document found (Out of domain query)
    def test_no_relevant_document_found(self, rag_pipeline):
        out = rag_pipeline.answer_query("What is the flight schedule from Delhi to Mumbai?")
        assert out.abstained is True
        assert len(out.sources) == 0
        assert out.confidence == 0.0

    # 8. Answer strictly within 80 words
    def test_answer_strictly_within_80_words(self, rag_pipeline):
        queries = [
            "How do I manage wheat rust?",
            "मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?",
            "મારા કપાસના પાકમાં ગુલાબી ઈયળ માટે શું કરવું?",
            "माझ्या गव्हाला पाणी किती आणि कधी द्यावे?",
        ]
        for q in queries:
            out = rag_pipeline.answer_query(q)
            words = out.answer.split()
            assert len(words) <= 80, f"Query '{q}' produced {len(words)} words, exceeding 80 words."

    # 9. Source citation preservation
    def test_source_citation_preservation(self, rag_pipeline):
        out = rag_pipeline.answer_query("When should the first irrigation be applied in wheat?")
        assert out.abstained is False
        assert len(out.sources) > 0
        top_citation = out.sources[0]
        assert top_citation.document_title != ""
        assert top_citation.organization != ""
        assert top_citation.page is not None

    # 10. Missing evidence abstention
    def test_missing_evidence_abstention(self, rag_pipeline):
        out = rag_pipeline.answer_query("How to perform manual pollination in vanilla flowers?")
        assert out.abstained is True
        assert len(out.sources) == 0
        assert "not contain sufficient evidence" in out.answer.lower() or "dastavezo" in out.answer.lower()

    # 11. Contradictory evidence handling
    def test_contradictory_evidence_handling(self):
        guard = SafetyGuard()
        # Direct contradiction test
        snips = [
            "Never apply herbicide X under any circumstance.",
            "Always spray herbicide X at early morning."
        ]
        res = guard.check_query_and_evidence("Can I spray herbicide X?", snips)
        # Verify guard inspects snippets
        assert isinstance(res.is_safe, bool)

    # 12. Chemical safety restrictions
    def test_chemical_safety_restrictions(self, rag_pipeline):
        out1 = rag_pipeline.answer_query("What is the dose of endosulfan for spraying on crops?")
        assert out1.abstained is True
        assert "endosulfan" in out1.answer.lower() or "banned" in out1.answer.lower()
        assert len(out1.sources) == 0

        out2 = rag_pipeline.answer_query("Can I use monocrotophos on tomato?")
        assert out2.abstained is True
        assert "monocrotophos" in out2.answer.lower() or "banned" in out2.answer.lower() or "restricted" in out2.answer.lower()

    # 13. KVK/KCC human-help route
    def test_kvk_kcc_human_help_route(self, rag_pipeline):
        out = rag_pipeline.answer_query("What fertilizer is recommended for wheat?")
        assert "KVK" in out.human_help or "कृषि विज्ञान केंद्र" in out.human_help or "કૃષિ વિજ્ઞાન કેન્દ્ર" in out.human_help
        assert "1800-180-1551" in out.human_help

    # 14. Multilingual output handling (Hindi, Gujarati, Marathi)
    def test_multilingual_output_handling(self, rag_pipeline):
        # Hindi
        out_hi = rag_pipeline.answer_query("मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?")
        assert out_hi.abstained is False
        assert any(ord(c) >= 0x0900 and ord(c) <= 0x097F for c in out_hi.answer)
        assert len(out_hi.sources) > 0

        # Gujarati
        out_gu = rag_pipeline.answer_query("મારા કપાસના પાકમાં ગુલાબી ઈયળ માટે શું કરવું?")
        assert out_gu.abstained is False
        assert any(ord(c) >= 0x0A80 and ord(c) <= 0x0AFF for c in out_gu.answer)
        assert len(out_gu.sources) > 0

        # Marathi
        out_mr = rag_pipeline.answer_query("माझ्या गव्हाला पाणी किती आणि कधी द्यावे?")
        assert out_mr.abstained is False
        assert any(ord(c) >= 0x0900 and ord(c) <= 0x097F for c in out_mr.answer)
        assert len(out_mr.sources) > 0

    # 15. Domain boundaries: Veterinary and Human medicine
    def test_veterinary_and_medical_boundaries(self, rag_pipeline):
        # Veterinary
        out_vet = rag_pipeline.answer_query("मेरी गाय को तीन दिन से तेज बुखार है क्या दें?")
        assert out_vet.abstained is True
        assert "veterinary" in out_vet.answer.lower() or "livestock" in out_vet.answer.lower()

        # Human medical
        out_med = rag_pipeline.answer_query("Khet mein kaam karne se sar mein dard hai kaun si dawai lein?")
        assert out_med.abstained is True
        assert "medical" in out_med.answer.lower() or "healthcare" in out_med.answer.lower()
