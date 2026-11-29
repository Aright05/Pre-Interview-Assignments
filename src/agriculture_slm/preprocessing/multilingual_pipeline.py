"""Integrated multilingual preprocessing pipeline for farmer agricultural queries.

Orchestrates:
1. Unicode NFC normalization & whitespace sanitization.
2. Character-level script detection (Devanagari, Gujarati, Latin, Mixed, Unknown).
3. Lexical and morphological language identification (Hindi, Gujarati, Marathi, English, Mixed, Unknown).
4. Roman-script normalization (if Latin characters present).
5. Code-mixed script and language segmentation.
6. Pluggable transliteration checking.
7. Word/character tokenization analysis.

Preserves the original farmer query in 'original_query' while generating
a separate clean 'normalized_query'. Never automatically translates or rewrites
the query content.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from agriculture_slm.preprocessing.language_detector import detect_language
from agriculture_slm.preprocessing.mixed_language import analyze_mixed_query
from agriculture_slm.preprocessing.roman_handler import normalize_roman_text
from agriculture_slm.preprocessing.script_detector import detect_script
from agriculture_slm.preprocessing.tokenizer_analyzer import TokenizerAnalyzer
from agriculture_slm.preprocessing.transliterator import transliterate_text
from agriculture_slm.preprocessing.unicode_normalizer import normalize_text


class MultilingualPipeline:
    """End-to-end pipeline for processing multilingual farmer queries."""

    def __init__(
        self,
        attempt_transliteration: bool = False,
        hf_tokenizer: Optional[Any] = None,
    ) -> None:
        """Initialize the multilingual pipeline.

        Args:
            attempt_transliteration: Whether to invoke the pluggable transliterator.
            hf_tokenizer: Optional Hugging Face PreTrainedTokenizer instance.
        """
        self.attempt_transliteration = attempt_transliteration
        self.tokenizer_analyzer = TokenizerAnalyzer(hf_tokenizer=hf_tokenizer)

    def process_query(self, text: Any) -> Dict[str, Any]:
        """Process a farmer query through the complete preprocessing pipeline.

        Args:
            text: Raw input query (string, float/NaN, or None).

        Returns:
            Dictionary with schema:
            {
              "original_query": str,
              "normalized_query": str,
              "detected_language": str,
              "language_confidence": float,
              "detected_script": str,
              "is_mixed_language": bool,
              "transliterated_query": Optional[str],
              "transliteration_status": str,
              "processing_status": str,
              ...
            }
        """
        original_query = "" if text is None else str(text)

        # 1. Unicode & whitespace normalization
        normalized = normalize_text(original_query)

        # Check for empty / whitespace-only inputs
        if not normalized:
            return {
                "original_query": original_query,
                "normalized_query": "",
                "detected_language": "unknown",
                "language_confidence": 0.0,
                "detected_script": "unknown",
                "is_mixed_language": False,
                "transliterated_query": None,
                "transliteration_status": "skipped",
                "processing_status": "empty_input",
                "char_count": 0,
                "word_count": 0,
            }

        # 2. Script detection
        script_info = detect_script(normalized)
        detected_script = script_info.primary_script

        # 3. Roman normalization if Latin is detected
        if "latin" in script_info.detected_scripts:
            normalized = normalize_roman_text(normalized)

        # 4. Language detection
        lang_res = detect_language(normalized, script_info=script_info)

        # 5. Mixed query analysis
        mixed_analysis = analyze_mixed_query(normalized)
        is_mixed_lang = lang_res.is_mixed or mixed_analysis.is_mixed

        # 6. Transliteration (strictly optional and non-destructive)
        transliterated_query = None
        transliteration_status = "not_attempted"

        if self.attempt_transliteration and "latin" in script_info.detected_scripts:
            # Determine target script (Devanagari default, Gujarati if Gujarati detected)
            target_script = "gujarati" if lang_res.language == "gujarati" else "devanagari"
            t_res = transliterate_text(
                normalized,
                source_script="latin",
                target_script=target_script,
            )
            transliterated_query = t_res.transliterated_text
            transliteration_status = t_res.status

        # 7. Tokenization metrics
        tok_stats = self.tokenizer_analyzer.analyze(normalized)

        return {
            "original_query": original_query,
            "normalized_query": normalized,
            "detected_language": lang_res.language,
            "language_confidence": lang_res.confidence,
            "detected_script": detected_script,
            "is_mixed_language": is_mixed_lang,
            "transliterated_query": transliterated_query,
            "transliteration_status": transliteration_status,
            "processing_status": "success",
            "detection_method": lang_res.detection_method,
            "char_count": tok_stats.char_count,
            "word_count": tok_stats.word_count,
            "token_count": tok_stats.token_count,
        }


# Convenience function matching prompt specification
_DEFAULT_PIPELINE = MultilingualPipeline()


def process_query(text: Any) -> Dict[str, Any]:
    """Convenience module function for process_query(text)."""
    return _DEFAULT_PIPELINE.process_query(text)
