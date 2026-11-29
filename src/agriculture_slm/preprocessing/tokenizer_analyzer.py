"""Tokenization efficiency and character/word ratio analyzer.

Compares tokenization characteristics across:
- Hindi native script (Devanagari)
- Gujarati native script (Gujarati)
- Marathi native script (Devanagari)
- Roman Hindi
- Roman Gujarati
- Roman Marathi
- Mixed-language / mixed-script queries

Does NOT pretend whitespace-separated words are model subword tokens.
Provides a clear distinction between character count, word count, subword token count,
tokens-per-word, and tokens-per-character. Supports an optional Hugging Face PreTrainedTokenizer
when provided by the caller, with a clean lightweight character/word fallback when no model
tokenizer is loaded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List, Optional


WORD_RE = re.compile(r"\b[\w\u0900-\u097F\u0A80-\u0AFF]+\b", re.UNICODE)


@dataclass
class TokenizationStats:
    """Metrics comparing character, word, and subword counts."""

    text: str
    char_count: int
    char_count_no_spaces: int
    word_count: int
    has_subword_tokenizer: bool
    token_count: Optional[int]
    tokens_per_word: Optional[float]
    tokens_per_char: Optional[float]
    method: str


class TokenizerAnalyzer:
    """Analyzes text lengths and tokenization ratios across Indic scripts and Roman transliterations."""

    def __init__(self, hf_tokenizer: Optional[Any] = None) -> None:
        """Initialize with an optional Hugging Face tokenizer instance."""
        self.hf_tokenizer = hf_tokenizer

    def analyze(self, text: str) -> TokenizationStats:
        """Calculate character, word, and token metrics.

        Args:
            text: Input string.

        Returns:
            TokenizationStats object with exact counts and ratios.
        """
        if not text:
            return TokenizationStats(
                text="",
                char_count=0,
                char_count_no_spaces=0,
                word_count=0,
                has_subword_tokenizer=self.hf_tokenizer is not None,
                token_count=0 if self.hf_tokenizer is not None else None,
                tokens_per_word=0.0 if self.hf_tokenizer is not None else None,
                tokens_per_char=0.0 if self.hf_tokenizer is not None else None,
                method="empty_input",
            )

        char_count = len(text)
        char_count_no_spaces = len(text.replace(" ", "").replace("\t", "").replace("\n", ""))
        words = WORD_RE.findall(text)
        word_count = len(words) if words else len(text.split())

        if self.hf_tokenizer is not None:
            try:
                tokens = self.hf_tokenizer.tokenize(text)
                token_count = len(tokens)
                tpw = round(token_count / max(1, word_count), 2)
                tpc = round(token_count / max(1, char_count), 4)
                return TokenizationStats(
                    text=text,
                    char_count=char_count,
                    char_count_no_spaces=char_count_no_spaces,
                    word_count=word_count,
                    has_subword_tokenizer=True,
                    token_count=token_count,
                    tokens_per_word=tpw,
                    tokens_per_char=tpc,
                    method="huggingface_subword_tokenizer",
                )
            except Exception as e:
                # Fallback if tokenizer invocation fails
                pass

        # Lightweight fallback: word & character analysis without pretending words are tokens
        return TokenizationStats(
            text=text,
            char_count=char_count,
            char_count_no_spaces=char_count_no_spaces,
            word_count=word_count,
            has_subword_tokenizer=False,
            token_count=None,
            tokens_per_word=None,
            tokens_per_char=None,
            method="word_and_character_counter_fallback",
        )

    def compare_script_variants(self, variants: Dict[str, str]) -> List[Dict[str, Any]]:
        """Compare multiple variants of a query across scripts.

        Args:
            variants: Mapping of variant_name -> text.

        Returns:
            List of dictionary records with comparative metrics.
        """
        results: List[Dict[str, Any]] = []
        for name, txt in variants.items():
            stats = self.analyze(txt)
            rec = asdict(stats)
            rec["variant_name"] = name
            results.append(rec)
        return results
