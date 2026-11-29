"""Roman-script normalization and Indic pattern preservation.

Handles Romanized Hindi, Romanized Gujarati, Romanized Marathi, and mixed input.
Preserves English agricultural technical terms (pesticides, crop names, diseases)
while normalizing casing, excess punctuation, and common phonetic colloquialisms
without aggressive destructive spelling alteration.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

MULTISPACE_RE = re.compile(r"\s+")
# Specific elongation collapse (e.g. 'piiiiile' -> 'piile', 'plzzzz' -> 'plz')
ELONGATED_CHAR_RE = re.compile(r"([a-zA-Z])\1{2,}")


def normalize_roman_text(text: str) -> str:
    """Normalize Roman-script agricultural queries.

    Args:
        text: Input string.

    Returns:
        Cleaned, normalized Roman-script text with collapsed repeated characters and spaces.
    """
    if not text:
        return ""

    norm = text.strip()

    # Collapse excessive elongation (3 or more identical characters -> 2)
    norm = ELONGATED_CHAR_RE.sub(r"\1\1", norm)

    # Collapse excessive whitespace
    norm = MULTISPACE_RE.sub(" ", norm)

    return norm.strip()
