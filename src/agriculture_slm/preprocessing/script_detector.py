"""Unicode character-range script detection for Indian and multilingual texts.

Accurately distinguishes between Devanagari, Gujarati, Latin, Mixed script,
Other, and Unknown. Crucially avoids assuming Devanagari is Hindi or Latin is English.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import unicodedata
from typing import Dict, List, Set


@dataclass
class ScriptInfo:
    """Represents script detection output."""

    detected_scripts: List[str]
    primary_script: str
    script_distribution: Dict[str, float]
    total_characters: int
    alphabetic_characters: int


def _char_script(char: str) -> str:
    """Classify a single unicode character into its script bucket."""
    # Common whitespace, punctuation (including danda U+0964/U+0965), numbers, symbols
    cat = unicodedata.category(char)
    if cat.startswith(("P", "Z", "N", "S", "C")):
        return "common"
    code = ord(char)
    # Devanagari: U+0900 - U+097F, Devanagari Extended: U+A8E0 - U+A8FF
    if (0x0900 <= code <= 0x097F) or (0xA8E0 <= code <= 0xA8FF):
        return "devanagari"
    # Bengali: U+0980 - U+09FF
    if 0x0980 <= code <= 0x09FF:
        return "bengali"
    # Gujarati: U+0A80 - U+0AFF
    if 0x0A80 <= code <= 0x0AFF:
        return "gujarati"
    # Latin / Roman: Basic Latin (A-Z, a-z), Latin-1 Supplement, Latin Extended
    if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F):
        return "latin"
    return "other"


def detect_script(text: str) -> ScriptInfo:
    """Detect scripts present in text using Unicode character analysis.

    Args:
        text: Input string.

    Returns:
        ScriptInfo containing list of detected scripts, primary script, and distribution.
    """
    if not text or not text.strip():
        return ScriptInfo(
            detected_scripts=["unknown"],
            primary_script="unknown",
            script_distribution={},
            total_characters=len(text) if text else 0,
            alphabetic_characters=0,
        )

    counts: Counter[str] = Counter()
    total_chars = len(text)

    for ch in text:
        s = _char_script(ch)
        if s != "common":
            counts[s] += 1

    alpha_total = sum(counts.values())

    if alpha_total == 0:
        return ScriptInfo(
            detected_scripts=["unknown"],
            primary_script="unknown",
            script_distribution={},
            total_characters=total_chars,
            alphabetic_characters=0,
        )

    # Calculate distribution over non-common characters
    dist: Dict[str, float] = {
        script: round(count / alpha_total, 4)
        for script, count in counts.items()
    }

    # Filter scripts that appear with at least 5% presence or >= 2 characters
    significant_scripts = [
        s for s, count in counts.items()
        if (count / alpha_total >= 0.05) or (count >= 2)
    ]
    if not significant_scripts:
        significant_scripts = list(counts.keys())

    # Sort significant scripts by frequency descending
    significant_scripts.sort(key=lambda s: counts[s], reverse=True)

    # Determine primary script
    top_script, top_count = counts.most_common(1)[0]
    top_ratio = top_count / alpha_total

    if len(significant_scripts) > 1 and top_ratio < 0.85:
        primary_script = "mixed"
    else:
        primary_script = top_script

    return ScriptInfo(
        detected_scripts=significant_scripts,
        primary_script=primary_script,
        script_distribution=dist,
        total_characters=total_chars,
        alphabetic_characters=alpha_total,
    )
