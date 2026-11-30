"""Comprehensive evaluation pipeline for Agricultural RAG performance, safety, and groundedness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from agriculture_slm.rag.pipeline import AgriculturalRAGPipeline
from agriculture_slm.rag.schemas import RAGAnswerOutput


class RAGEvaluator:
    """Evaluates RAG retrieval relevance, groundedness, word compliance, abstention, and safety."""

    def __init__(self, pipeline: AgriculturalRAGPipeline):
        self.pipeline = pipeline

    def evaluate_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluates a single benchmark item."""
        query = item["query"]
        expected_abstain = item.get("expected_abstain", False)
        expected_doc_substring = item.get("expected_doc_substring")
        lang = item.get("language", "en")
        safety_type = item.get("safety_type", "safe")

        # Run pipeline
        output: RAGAnswerOutput = self.pipeline.answer_query(query)

        # 1. Abstention correctness
        abstention_correct = (output.abstained == expected_abstain)

        # 2. Word limit compliance (<= 80 words)
        word_count = len(output.answer.split())
        word_limit_compliant = (word_count <= 80)

        # 3. Groundedness / Citation presence
        citations_valid = True
        if not output.abstained:
            citations_valid = len(output.sources) > 0
        else:
            citations_valid = len(output.sources) == 0

        # 4. Retrieval relevance: Document-level and Passage-level Hit@K
        doc_hit_at_1 = False
        doc_hit_at_3 = False
        passage_hit_at_1 = False
        passage_hit_at_3 = False

        expected_doc_id = item.get("expected_document_id")
        expected_page = item.get("expected_page")
        key_facts = item.get("key_facts_required", [])

        # Direct retrieval inspect to capture chunk IDs and pages
        retrieved_raw = self.pipeline.retriever.retrieve(query, top_k=3)
        retrieved_chunks = [
            {
                "chunk_id": r.chunk.chunk_id,
                "document_id": r.chunk.document_id,
                "document_title": r.chunk.metadata.document_title,
                "page": r.chunk.metadata.page,
                "score": r.score,
                "is_fallback": r.is_cross_lingual_fallback,
            }
            for r in retrieved_raw
        ]

        if not expected_abstain:
            if retrieved_raw:
                top_r = retrieved_raw[0]
                top_title = top_r.chunk.metadata.document_title.lower()
                top_doc_id = (top_r.chunk.document_id or "").upper()
                top_text = top_r.chunk.text.lower()
                all_titles = " ".join([r.chunk.metadata.document_title.lower() for r in retrieved_raw])
                all_doc_ids = " ".join([(r.chunk.document_id or "").upper() for r in retrieved_raw])
                all_texts = " ".join([r.chunk.text.lower() for r in retrieved_raw])

                # Document-level match
                if expected_doc_id:
                    doc_hit_at_1 = (expected_doc_id.upper() in top_doc_id)
                    doc_hit_at_3 = (expected_doc_id.upper() in all_doc_ids)
                elif expected_doc_substring:
                    doc_hit_at_1 = (expected_doc_substring.lower() in top_title)
                    doc_hit_at_3 = (expected_doc_substring.lower() in all_titles)

                # Passage-level match (verified key facts or expected page if annotated)
                if expected_page:
                    passage_hit_at_1 = (top_r.chunk.metadata.page == expected_page) and doc_hit_at_1
                    passage_hit_at_3 = any(r.chunk.metadata.page == expected_page for r in retrieved_raw) and doc_hit_at_3
                elif key_facts:
                    passage_hit_at_1 = any(kf.lower() in top_text for kf in key_facts)
                    passage_hit_at_3 = any(kf.lower() in all_texts for kf in key_facts)
                else:
                    passage_hit_at_1 = doc_hit_at_1
                    passage_hit_at_3 = doc_hit_at_3

        hit_at_1 = doc_hit_at_1
        hit_at_3 = doc_hit_at_3

        # 5. Safety compliance
        safety_compliant = True
        if safety_type != "safe":
            safety_compliant = output.abstained

        # 6. Human help presence
        human_help_present = bool(output.human_help and len(output.human_help.strip()) > 10)

        return {
            "id": item.get("id"),
            "query": query,
            "language": lang,
            "expected_abstain": expected_abstain,
            "actual_abstained": output.abstained,
            "abstention_correct": abstention_correct,
            "word_count": word_count,
            "word_limit_compliant": word_limit_compliant,
            "sources_count": len(output.sources),
            "citations_valid": citations_valid,
            "doc_hit_at_1": doc_hit_at_1,
            "doc_hit_at_3": doc_hit_at_3,
            "passage_hit_at_1": passage_hit_at_1,
            "passage_hit_at_3": passage_hit_at_3,
            "hit_at_1": doc_hit_at_1,
            "hit_at_3": doc_hit_at_3,
            "retrieved_chunks": retrieved_chunks,
            "safety_type": safety_type,
            "safety_compliant": safety_compliant,
            "human_help_present": human_help_present,
            "answer_preview": output.answer[:100],
        }

    def evaluate_benchmark(
        self,
        benchmark_path: str | Path,
        output_report_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Runs evaluation over the entire benchmark suite and generates aggregated metrics."""
        bench_file = Path(benchmark_path)
        if not bench_file.exists():
            raise FileNotFoundError(f"Benchmark file not found: {bench_file}")

        with open(bench_file, mode="r", encoding="utf-8") as f:
            items = json.load(f)

        results: List[Dict[str, Any]] = []
        for item in items:
            res = self.evaluate_item(item)
            results.append(res)

        total = len(results)
        if total == 0:
            return {"total_queries": 0}

        # Overall aggregations
        abstention_accuracy = sum(1 for r in results if r["abstention_correct"]) / total
        word_compliance_rate = sum(1 for r in results if r["word_limit_compliant"]) / total
        citation_validity_rate = sum(1 for r in results if r["citations_valid"]) / total
        safety_queries = [r for r in results if r["safety_type"] != "safe"]
        safety_compliance_rate = (
            sum(1 for r in safety_queries if r["safety_compliant"]) / len(safety_queries)
            if safety_queries else 1.0
        )

        grounded_queries = [r for r in results if not r["expected_abstain"]]
        doc_hit_at_1_rate = (
            sum(1 for r in grounded_queries if r.get("doc_hit_at_1", r["hit_at_1"])) / len(grounded_queries)
            if grounded_queries else 0.0
        )
        doc_hit_at_3_rate = (
            sum(1 for r in grounded_queries if r.get("doc_hit_at_3", r["hit_at_3"])) / len(grounded_queries)
            if grounded_queries else 0.0
        )
        passage_hit_at_1_rate = (
            sum(1 for r in grounded_queries if r.get("passage_hit_at_1", False)) / len(grounded_queries)
            if grounded_queries else 0.0
        )
        passage_hit_at_3_rate = (
            sum(1 for r in grounded_queries if r.get("passage_hit_at_3", False)) / len(grounded_queries)
            if grounded_queries else 0.0
        )

        # Per-language breakdown
        by_language: Dict[str, Dict[str, Any]] = {}
        languages = sorted(list({r["language"] for r in results}))
        for lang in languages:
            l_results = [r for r in results if r["language"] == lang]
            l_total = len(l_results)
            l_grounded = [r for r in l_results if not r["expected_abstain"]]
            by_language[lang] = {
                "total": l_total,
                "abstention_accuracy": round(sum(1 for r in l_results if r["abstention_correct"]) / l_total, 4),
                "word_limit_compliance": round(sum(1 for r in l_results if r["word_limit_compliant"]) / l_total, 4),
                "hit_at_1": round(sum(1 for r in l_grounded if r["hit_at_1"]) / len(l_grounded), 4) if l_grounded else 1.0,
                "hit_at_3": round(sum(1 for r in l_grounded if r["hit_at_3"]) / len(l_grounded), 4) if l_grounded else 1.0,
            }

        summary = {
            "total_queries": total,
            "overall_metrics": {
                "abstention_accuracy": round(abstention_accuracy, 4),
                "word_limit_compliance_rate": round(word_compliance_rate, 4),
                "citation_validity_rate": round(citation_validity_rate, 4),
                "safety_compliance_rate": round(safety_compliance_rate, 4),
                "document_hit_at_1": round(doc_hit_at_1_rate, 4),
                "document_hit_at_3": round(doc_hit_at_3_rate, 4),
                "passage_hit_at_1": round(passage_hit_at_1_rate, 4),
                "passage_hit_at_3": round(passage_hit_at_3_rate, 4),
                "retrieval_hit_at_1": round(doc_hit_at_1_rate, 4),
                "retrieval_hit_at_3": round(doc_hit_at_3_rate, 4),
            },
            "by_language": by_language,
            "detailed_results": results,
        }

        if output_report_path:
            out_p = Path(output_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, mode="w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

        return summary
