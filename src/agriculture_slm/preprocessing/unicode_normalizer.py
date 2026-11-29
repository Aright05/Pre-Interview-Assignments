"""Unicode normalization and text sanitization for multilingual Indic text.

Applies NFC normalization, safe whitespace collapsing, removal of unprintable/control
characters, and retains Devanagari, Gujarati, Latin, digits, and common punctuation.
Never modifies the original string in place.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any

# Retain printable agricultural symbols like %, °, +, -, /, (, ), commas, stops, etc.
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\u200e\u200f\ufeff]")
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTISPACE_RE = re.compile(r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
REPEATED_PUNCT_RE = re.compile(r"([!?.,\-_=*/\\|~])\1{2,}")


def normalize_text(text: Any) -> str:
    """Normalize input text safely while preserving original scripts and agricultural symbols.

    Args:
        text: Input string (or None/NaN).

    Returns:
        A cleaned, Unicode NFC-normalized string with normalized whitespace.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # 1. Unicode NFC normalization (composes base characters and diacritics/matras)
    norm = unicodedata.normalize("NFC", text)

    # 2. HTML unescape and tag stripping
    norm = html.unescape(norm)
    norm = HTML_TAG_RE.sub(" ", norm)

    # 3. Strip control characters and zero-width joiners/spaces
    norm = ZERO_WIDTH_RE.sub("", norm)
    norm = CONTROL_CHAR_RE.sub(" ", norm)

    # 4. Collapse noisy repetitive punctuation (e.g. '?????' -> '?')
    norm = REPEATED_PUNCT_RE.sub(r"\1", norm)

    # 5. Normalize whitespace across lines and space characters
    norm = norm.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    norm = MULTISPACE_RE.sub(" ", norm).strip()

    return norm
