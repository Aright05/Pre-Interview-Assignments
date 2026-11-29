"""Segmentation and structured representation of mixed-script and mixed-language agricultural queries.

Examples:
    "गेहूं crop ke patte yellow ho rahe hain"
    "મારા cotton ના પાકમાં disease છે"
    "माझ्या wheat crop ला पाणी किती द्यावे"
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List

from agriculture_slm.preprocessing.script_detector import detect_script


WORD_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[\u0A80-\u0AFF]+|[A-Za-z0-9]+|[^\s\w]+", re.UNICODE)


@dataclass
class SegmentInfo:
    """A segment of text sharing a consistent script/language attribute."""

    text: str
    script: str
    is_technical_term: bool = False


@dataclass
class MixedAnalysis:
    """Detailed breakdown of a mixed-script query."""

    is_mixed: bool
    detected_scripts: List[str]
    segments: List[Dict[str, Any]]
    native_tokens: List[str]
    roman_tokens: List[str]


KNOWN_AGRI_TECHNICAL_TERMS = {
    "crop", "disease", "pest", "insect", "yellow", "blight", "rust", "borer",
    "whitefly", "cotton", "wheat", "paddy", "rice", "tomato", "potato", "mustard",
    "fertilizer", "spray", "water", "seed", "rate", "variety", "dose", "rot",
    "wilt", "leaf", "leaves", "weed", "soil", "virus", "fungus",
}


def analyze_mixed_query(text: str) -> MixedAnalysis:
    """Analyze mixed-script and code-mixed queries into structured segments.

    Args:
        text: Input query string.

    Returns:
        MixedAnalysis object containing segment breakdown and token categorization.
    """
    if not text or not text.strip():
        return MixedAnalysis(
            is_mixed=False,
            detected_scripts=[],
            segments=[],
            native_tokens=[],
            roman_tokens=[],
        )

    script_info = detect_script(text)
    is_mixed = len(script_info.detected_scripts) > 1 or script_info.primary_script == "mixed"

    tokens = WORD_TOKEN_RE.findall(text)
    segments: List[SegmentInfo] = []
    native_tokens: List[str] = []
    roman_tokens: List[str] = []

    current_script = None
    current_tokens: List[str] = []

    for t in tokens:
        t_script_info = detect_script(t)
        s = t_script_info.primary_script
        is_tech = t.lower() in KNOWN_AGRI_TECHNICAL_TERMS

        if s in ("devanagari", "gujarati"):
            native_tokens.append(t)
        elif s == "latin":
            roman_tokens.append(t)

        if current_script is None:
            current_script = s
            current_tokens.append(t)
        elif current_script == s:
            current_tokens.append(t)
        else:
            # flush current segment
            segments.append(
                SegmentInfo(
                    text=" ".join(current_tokens),
                    script=current_script,
                    is_technical_term=all(tok.lower() in KNOWN_AGRI_TECHNICAL_TERMS for tok in current_tokens),
                )
            )
            current_script = s
            current_tokens = [t]

    if current_tokens and current_script is not None:
        segments.append(
            SegmentInfo(
                text=" ".join(current_tokens),
                script=current_script,
                is_technical_term=all(tok.lower() in KNOWN_AGRI_TECHNICAL_TERMS for tok in current_tokens),
            )
        )

    return MixedAnalysis(
        is_mixed=is_mixed,
        detected_scripts=script_info.detected_scripts,
        segments=[asdict(seg) for seg in segments],
        native_tokens=native_tokens,
        roman_tokens=roman_tokens,
    )
