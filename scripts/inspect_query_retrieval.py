import sys
import json
sys.path.insert(0, "src")

from agriculture_slm.rag.pipeline import AgriculturalRAGPipeline

pipeline = AgriculturalRAGPipeline()
pipeline.index_documents("data/raw/agricultural_documents")

query = "How can I manage rice leaf blast?"

# 1. Probed lexical matches across all 384 chunks
raw_results = pipeline.retriever.retrieve(query, top_k=3, min_score=0.01)

print("=== RAW CANDIDATE PASSAGES IN INDEX (Before Abstention Filter) ===")
if not raw_results:
    print("No passages matched.")
else:
    for r in raw_results:
        print(f"Candidate #{r.rank} | Relevance Score: {r.score:.3f}")
        print(f"Document Title:       {r.chunk.metadata.document_title}")
        print(f"Source Organization:  {r.chunk.metadata.organization}")
        print(f"Page Number:          Page {r.chunk.metadata.page}")
        print(f"Passage Text:\n\"{r.chunk.text}\"\n")

# 2. Final pipeline output with safety and abstention guardrails
output = pipeline.answer_query(query)

print("=== FINAL PIPELINE JSON RESPONSE ===")
print(json.dumps(output.model_dump(), indent=2, ensure_ascii=False))
