"""Data schemas for Phase 7 Supervised Fine-Tuning (SFT) dataset."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


TaskType = Literal[
    "query_understanding",
    "crop_identification",
    "category_classification",
    "entity_extraction",
    "grounded_qa",
    "abstention",
]

ScriptType = Literal["native", "roman", "mixed", "unknown"]


class SFTExample(BaseModel):
    """Standardized schema for instruction-tuning examples."""
    instruction: str = Field(description="System/task instruction guiding the SLM")
    input: str = Field(description="User prompt or farmer question with optional reference context")
    output: str = Field(description="Target model response (JSON or grounded text answer)")
    language: str = Field(description="Language code (hi, gu, mr, en, mixed, unknown)")
    script: ScriptType = Field(description="Script classification (native, roman, mixed, unknown)")
    task_type: TaskType = Field(description="Agricultural task category")
    source_reference: str = Field(description="Provenance tag or document title citing official source")
    record_id: Optional[str] = Field(default=None, description="Unique source record identifier if available")
