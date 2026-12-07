"""Rule-based query understanding parser for Task 1.

Reuses the Phase 4 preprocessing pipeline (multilingual_pipeline.py) for text normalization
and language/script identification. Extracts crop, query_category, and specific_entity.
Produces validated JSON complying with QueryUnderstandingOutput schema.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from agriculture_slm.preprocessing.multilingual_pipeline import MultilingualPipeline, process_query
from agriculture_slm.query_parser.crop_extractor import extract_crop
from agriculture_slm.query_parser.entity_extractor import extract_category_and_entity
from agriculture_slm.query_parser.schemas import ConfidenceScores, QueryUnderstandingOutput
from agriculture_slm.query_parser.taxonomy import VALID_CATEGORIES


# Mapping from preprocessing language names to standard ISO 639-1 / BCP 47 codes
LANG_CODE_MAP = {
    "hindi": "hi",
    "gujarati": "gu",
    "marathi": "mr",
    "bengali": "bn",
    "bn": "bn",
    "english": "en",
    "mixed": "mixed",
    "unknown": "unknown",
}


class RuleBasedQueryParser:
    """Rule-based baseline parser for Task 1 Farmer Query Understanding."""

    def __init__(self, preprocessing_pipeline: Optional[MultilingualPipeline] = None) -> None:
        """Initialize parser, reusing or instantiating Phase 4 MultilingualPipeline."""
        self.pipeline = preprocessing_pipeline or MultilingualPipeline(attempt_transliteration=False)

    def parse(self, query: Any) -> QueryUnderstandingOutput:
        """Parse raw farmer question into structured QueryUnderstandingOutput.

        Args:
            query: Raw farmer question (string, or None/NaN).

        Returns:
            Validated QueryUnderstandingOutput Pydantic object.
        """
        raw_text = "" if query is None else str(query)

        # 1. Reuse Phase 4 multilingual preprocessing
        prep_res = self.pipeline.process_query(raw_text)
        normalized = prep_res["normalized_query"]
        lang_str = prep_res["detected_language"]
        iso_lang = LANG_CODE_MAP.get(lang_str, "unknown")
        raw_script = prep_res["detected_script"]

        # Map script to schema format ('native', 'roman', 'mixed', 'unknown')
        if raw_script in ("devanagari", "gujarati", "bengali"):
            script_label = "native"
        elif raw_script == "latin":
            script_label = "roman"
        elif raw_script == "mixed":
            script_label = "mixed"
        else:
            script_label = "unknown"

        # Edge case: Empty or whitespace query
        if not normalized:
            return QueryUnderstandingOutput(
                original_query=raw_text,
                crop=None,
                query_category="unknown",
                specific_entity=None,
                language=iso_lang,
                script=script_label,
                confidence=ConfidenceScores(
                    crop=0.0,
                    query_category=0.0,
                    specific_entity=0.0,
                ),
            )

        # 2. Extract crop
        crop_name, crop_conf = extract_crop(normalized)

        # 3. Extract query category and specific entity
        category, cat_conf, entity, entity_conf = extract_category_and_entity(normalized)

        if category not in VALID_CATEGORIES:
            category = "unknown"
            cat_conf = 0.0

        return QueryUnderstandingOutput(
            original_query=raw_text,
            crop=crop_name,
            query_category=category,
            specific_entity=entity,
            language=iso_lang,
            script=script_label,
            confidence=ConfidenceScores(
                crop=round(crop_conf, 2),
                query_category=round(cat_conf, 2),
                specific_entity=round(entity_conf, 2),
            ),
        )

    def parse_to_dict(self, query: Any) -> Dict[str, Any]:
        """Convenience helper returning standard Python dict representation."""
        output = self.parse(query)
        return output.model_dump()


# Module-level default instance
_DEFAULT_PARSER = RuleBasedQueryParser()


def parse_query(query: Any) -> QueryUnderstandingOutput:
    """Convenience module function for parsing raw queries."""
    return _DEFAULT_PARSER.parse(query)
