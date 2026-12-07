"""Multilingual crop dictionary and extractor with inflection support.

Loads crop stems and aliases from configs/agricultural_vocabularies.yaml.
Supports morphological suffixes:
- Devanagari (Marathi/Hindi): -ला, -ची, -चे, -च्या, -वर, -ने, -तील, -त, -हुन
- Gujarati: -ના, -નો, -ની, -નું, -માં
- Roman: -la, -chi, -che, -chya, -na, -ma, -me, -var
Avoids false substring matches by checking token boundaries.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple

# Inflection suffix patterns for agglutinative Indian language nouns
DEV_SUFFIXES = r"(?:ावरील|वरील|ाला|ला|ची|चे|च्या|वर|ने|तील|त|हुन|साठी|मध्ये|ा|ी|े|ै|ो|ौ|ं|ँ)*"
BEN_SUFFIXES = r"(?:ের|ে|তে|য়|য়ে|র|কে|গুলো|গুলি|টা|টি|গুলোয়|দের)*"
GUJ_SUFFIXES = r"(?:ા|ી|ે|ો|ં|ના|નો|ની|નું|માં|થી)*"
ROMAN_SUFFIXES = r"(?:la|chi|che|chya|var|na|no|ni|nu|ma|me|ke|ki|ka)?"


def _load_crop_patterns() -> List[Tuple[re.Pattern, str, float]]:
    """Compile crop matchers from YAML configuration or built-in fallback."""
    cfg_path = Path("configs/agricultural_vocabularies.yaml")
    patterns: List[Tuple[re.Pattern, str, float]] = []

    crops_data = None
    if cfg_path.exists():
        try:
            import yaml
            with cfg_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                crops_data = data.get("crops")
        except Exception:
            pass

    if not crops_data:
        # Minimal built-in fallback if YAML is absent
        from agriculture_slm.query_parser.crop_extractor_fallback import FALLBACK_CROPS
        crops_data = FALLBACK_CROPS

    for crop_key, crop_info in crops_data.items():
        canonical = crop_info.get("canonical", crop_key)
        stems = crop_info.get("stems", {})
        exact_aliases = crop_info.get("exact_aliases", [])

        # 1. Exact aliases (word-boundary matched)
        for alias in exact_aliases:
            p = re.compile(rf"(?:\b|^|\s){re.escape(alias.lower())}(?:\b|$|\s)", re.I)
            patterns.append((p, canonical, 0.95))

        # 2. Devanagari stems with inflection expansion
        for stem in stems.get("devanagari", []):
            pat_str = rf"(?:^|\s|[^\u0900-\u097F]){re.escape(stem)}{DEV_SUFFIXES}(?:$|\s|[^\u0900-\u097F])"
            p = re.compile(pat_str, re.UNICODE)
            patterns.append((p, canonical, 0.95 if len(stem) >= 3 else 0.85))

        # 3. Bengali stems with inflection expansion
        for stem in stems.get("bengali", []):
            pat_str = rf"(?:^|\s|[^\u0980-\u09FF]){re.escape(stem)}{BEN_SUFFIXES}(?:$|\s|[^\u0980-\u09FF])"
            p = re.compile(pat_str, re.UNICODE)
            patterns.append((p, canonical, 0.95 if len(stem) >= 3 else 0.85))

        # 4. Gujarati stems with inflection expansion
        for stem in stems.get("gujarati", []):
            pat_str = rf"(?:^|\s|[^\u0A80-\u0AFF]){re.escape(stem)}{GUJ_SUFFIXES}(?:$|\s|[^\u0A80-\u0AFF])"
            p = re.compile(pat_str, re.UNICODE)
            patterns.append((p, canonical, 0.95 if len(stem) >= 3 else 0.85))

        # 4. Roman stems with optional inflection suffix and word boundary
        for stem in stems.get("roman", []):
            pat_str = rf"\b{re.escape(stem.lower())}{ROMAN_SUFFIXES}\b"
            p = re.compile(pat_str, re.I)
            patterns.append((p, canonical, 0.95 if len(stem) >= 4 else 0.85))

    # Sort patterns by pattern length descending to match specific phrases before short stems
    patterns.sort(key=lambda x: len(x[0].pattern), reverse=True)
    return patterns


_COMPILED_PATTERNS = _load_crop_patterns()


def extract_crop(text: str) -> Tuple[Optional[str], float]:
    """Extract canonical crop name and confidence from query text.

    Args:
        text: Normalized query string.

    Returns:
        (canonical_crop_name or None, confidence_score between 0.0 and 1.0)
    """
    if not text or not text.strip():
        return None, 0.0

    low = text.lower()

    for pattern, canonical, conf in _COMPILED_PATTERNS:
        if pattern.search(low):
            return canonical, conf

    return None, 0.0


# Expose CROP_DICTIONARY for backward compatibility
CROP_DICTIONARY: Dict[str, Set[str]] = {
    "wheat": {"wheat", "gehu", "gehun", "ghau", "gahu", "गेहूं", "गहू", "ઘઉં"},
    "rice": {"rice", "paddy", "dhan", "chawal", "bhat", "धान", "भात", "ડાંગર"},
    "cotton": {"cotton", "kapas", "kapus", "कपास", "कापूस", "કપાસ"},
    "mustard": {"mustard", "sarson", "rai", "सरसों", "मोहरी", "રાઈ"},
    "potato": {"potato", "aloo", "aalu", "batata", "आलू", "બટાકા"},
    "tomato": {"tomato", "tamatar", "tameta", "टमाटर", "ટમેટા"},
    "onion": {"onion", "pyaz", "kanda", "dungri", "कांदा", "ડુંગળી"},
}
