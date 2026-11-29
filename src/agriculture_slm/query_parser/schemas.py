"""Pydantic schemas and data contracts for Task 1 Farmer Query Understanding."""

from __future__ import annotations

from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# Standard Task 1 Query Category Taxonomy
QueryCategoryType = Literal[
    "disease",
    "pest",
    "fertilizer",
    "irrigation",
    "weather",
    "soil",
    "seed",
    "weed",
    "government_scheme",
    "market_price",
    "general_advisory",
    "unknown",
]


class ConfidenceScores(BaseModel):
    """Calibrated confidence scores for extracted slots."""

    crop: float = Field(ge=0.0, le=1.0, description="Confidence in crop identification.")
    query_category: float = Field(ge=0.0, le=1.0, description="Confidence in query category classification.")
    specific_entity: float = Field(ge=0.0, le=1.0, description="Confidence in specific entity extraction.")


class QueryUnderstandingOutput(BaseModel):
    """Standard JSON output schema for Task 1 Farmer Query Understanding."""

    original_query: str = Field(description="The exact raw farmer question preserved without modification.")
    crop: Optional[str] = Field(default=None, description="Identified normalized canonical crop name, or null if absent/uncertain.")
    query_category: QueryCategoryType = Field(default="unknown", description="Categorical taxonomy classification.")
    specific_entity: Optional[str] = Field(default=None, description="Specific pest, disease, fertilizer, variety, or symptom extracted, or null.")
    language: str = Field(description="ISO 639-1 / BCP 47 code (e.g., 'hi', 'gu', 'mr', 'en', 'mixed', 'unknown').")
    script: str = Field(description="Detected script type ('native', 'roman', 'mixed', 'unknown').")
    confidence: ConfidenceScores = Field(description="Confidence scores for crop, query_category, and specific_entity.")

    @field_validator("original_query")
    @classmethod
    def validate_original_query(cls, v: str) -> str:
        # Returns raw text as string
        return "" if v is None else str(v)
