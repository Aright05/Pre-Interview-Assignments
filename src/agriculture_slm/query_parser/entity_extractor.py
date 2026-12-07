"""Multilingual specific entity extraction and category classification.

Loads configurable category and entity patterns from configs/agricultural_vocabularies.yaml.
Strictly distinguishes between:
1. Confirmed diseases (pathogen/diagnostic disease name -> 'disease')
2. General symptoms (e.g., yellowing leaves, spots -> 'general_advisory' or symptom entity)
3. Pests & insects (including Gujarati કીડા/ઇયળ, Marathi अळी/कीड, Hindi कीड़े -> 'pest')
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple


def _load_category_patterns() -> List[Tuple[re.Pattern, str, str, float]]:
    """Load and compile category patterns from configs/agricultural_vocabularies.yaml."""
    cfg_path = Path("configs/agricultural_vocabularies.yaml")
    patterns: List[Tuple[re.Pattern, str, str, float]] = []

    cat_data = None
    if cfg_path.exists():
        try:
            import yaml
            with cfg_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                cat_data = data.get("category_patterns")
        except Exception:
            pass

    if not cat_data:
        # Minimal fallback
        from agriculture_slm.query_parser.entity_extractor_fallback import FALLBACK_PATTERNS
        return FALLBACK_PATTERNS

    for cat_key, cat_info in cat_data.items():
        # If cat_key is symptom_general, category is specified in cat_info.get("category", "general_advisory")
        assigned_cat = cat_info.get("category", cat_key)
        for item in cat_info.get("patterns", []):
            pat_str = item.get("pattern")
            entity = item.get("entity")
            conf = float(item.get("confidence", 0.85))
            if pat_str:
                p = re.compile(pat_str, re.I | re.UNICODE)
                patterns.append((p, assigned_cat, entity, conf))

    return patterns


_COMPILED_ENTITY_PATTERNS = _load_category_patterns()


def extract_category_and_entity(
    text: str,
) -> Tuple[str, float, Optional[str], float]:
    """Identify query category and specific entity from text using configurable patterns.

    Args:
        text: Normalized query string.

    Returns:
        (category, category_confidence, specific_entity, entity_confidence)
    """
    if not text or not text.strip():
        return "unknown", 0.0, None, 0.0

    # Search entity patterns in priority order
    for pattern, cat, entity, conf in _COMPILED_ENTITY_PATTERNS:
        match = pattern.search(text)
        if match:
            return cat, conf, entity, conf

    # General fallback for vague agricultural advisory queries
    low = text.lower()
    if any(w in low for w in ("how to grow", "cultivation", "kheti", "pak", "farming", "lagwad", "upay", "চাষ")):
        return "general_advisory", 0.65, "cultivation practices", 0.60

    return "unknown", 0.0, None, 0.0
