"""Comprehensive unit tests for the Phase 4 multilingual preprocessing pipeline.

Tests all required test cases:
1. Hindi native
2. Gujarati native
3. Marathi native
4. Roman Hindi
5. Roman Gujarati
6. Roman Marathi
7. Hindi-English mixed
8. Gujarati-English mixed
9. Marathi-English mixed
10. Empty query
11. Whitespace-only query
12. Unknown language input
13. Punctuation-heavy input
14. Unicode normalization test
15. Original-query preservation test
"""

from __future__ import annotations

import unittest

from agriculture_slm.preprocessing.multilingual_pipeline import (
    MultilingualPipeline,
    process_query,
)
from agriculture_slm.preprocessing.script_detector import detect_script
from agriculture_slm.preprocessing.unicode_normalizer import normalize_text


class TestMultilingualPreprocessing(unittest.TestCase):
    """Test suite for multilingual text preprocessing."""

    def test_1_hindi_native(self) -> None:
        text = "गेहूं के पत्ते पीले हो रहे हैं"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "devanagari")
        self.assertEqual(res["detected_language"], "hindi")
        self.assertFalse(res["is_mixed_language"])
        self.assertGreater(res["language_confidence"], 0.6)

    def test_2_gujarati_native(self) -> None:
        text = "ઘઉંના પાંદડા પીળા થઈ રહ્યા છે"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "gujarati")
        self.assertEqual(res["detected_language"], "gujarati")
        self.assertFalse(res["is_mixed_language"])
        self.assertGreaterEqual(res["language_confidence"], 0.9)

    def test_3_marathi_native(self) -> None:
        text = "गव्हाची पाने पिवळी पडत आहेत"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "devanagari")
        self.assertEqual(res["detected_language"], "marathi")
        self.assertFalse(res["is_mixed_language"])
        self.assertGreater(res["language_confidence"], 0.6)

    def test_4_roman_hindi(self) -> None:
        text = "gehu ke patte pile ho rhe h"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "latin")
        self.assertEqual(res["detected_language"], "hindi")
        self.assertFalse(res["is_mixed_language"])

    def test_5_roman_gujarati(self) -> None:
        text = "gujarat ma kapas na paan pila thay che"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "latin")
        self.assertEqual(res["detected_language"], "gujarati")
        self.assertFalse(res["is_mixed_language"])

    def test_6_roman_marathi(self) -> None:
        text = "majhya shetatil pik changle nahi"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "latin")
        self.assertEqual(res["detected_language"], "marathi")
        self.assertFalse(res["is_mixed_language"])

    def test_7_hindi_english_mixed(self) -> None:
        text = "गेहूं crop ke patte yellow ho rahe hain"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertTrue(res["is_mixed_language"])
        self.assertIn("hindi", res["detection_method"].lower())

    def test_8_gujarati_english_mixed(self) -> None:
        text = "મારા cotton ના પાકમાં disease છે"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertTrue(res["is_mixed_language"])

    def test_9_marathi_english_mixed(self) -> None:
        text = "माझ्या wheat crop ला पाणी द्यावे"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertTrue(res["is_mixed_language"])

    def test_10_empty_query(self) -> None:
        res = process_query("")
        self.assertEqual(res["original_query"], "")
        self.assertEqual(res["normalized_query"], "")
        self.assertEqual(res["detected_language"], "unknown")
        self.assertEqual(res["processing_status"], "empty_input")
        self.assertEqual(res["language_confidence"], 0.0)

    def test_11_whitespace_only_query(self) -> None:
        res = process_query("   \t  \n  ")
        self.assertEqual(res["original_query"], "   \t  \n  ")
        self.assertEqual(res["normalized_query"], "")
        self.assertEqual(res["detected_language"], "unknown")
        self.assertEqual(res["processing_status"], "empty_input")

    def test_12_unknown_language_input(self) -> None:
        text = "qwerty asdfgh zxcvbn"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "latin")
        self.assertEqual(res["detected_language"], "unknown")
        self.assertLessEqual(res["language_confidence"], 0.3)

    def test_13_punctuation_heavy_input(self) -> None:
        text = "Wheat crop ????!!!!!..... yellow spots???"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        # Verify repeated punctuation is collapsed
        self.assertNotIn("????", res["normalized_query"])
        self.assertNotIn("!!!!!", res["normalized_query"])
        self.assertIn("yellow spots", res["normalized_query"])

    def test_14_unicode_normalization(self) -> None:
        # Combining character form (NFD) vs Precomposed (NFC)
        # e.g., 'e' + combining acute accent U+0301 -> 'é' U+00E9
        decomposed = "cafe\u0301"
        norm = normalize_text(decomposed)
        self.assertEqual(norm, "café")
        self.assertEqual(len(norm), 4)

    def test_15_original_query_preservation(self) -> None:
        raw_text = "   Kisan query with   <b>HTML</b> and \t raw casing!   "
        res = process_query(raw_text)
        self.assertEqual(res["original_query"], raw_text)
        self.assertEqual(res["normalized_query"], "Kisan query with HTML and raw casing!")

    def test_16_bengali_native_only(self) -> None:
        text = "টমেটো গাছের পাতা হলুদ হয়ে যাচ্ছে।"
        sc = detect_script(text)
        self.assertEqual(sc.primary_script, "bengali")
        self.assertEqual(sc.detected_scripts, ["bengali"])
        self.assertNotIn("devanagari", sc.script_distribution)

        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "bengali")
        self.assertEqual(res["detected_language"], "bn")
        self.assertEqual(res["detection_method"], "script_direct_bengali")
        self.assertFalse(res["is_mixed_language"])
        self.assertGreaterEqual(res["language_confidence"], 0.9)

    def test_17_bengali_english_mixed(self) -> None:
        text = "ধানের leaf spot রোগের treatment কী?"
        res = process_query(text)
        self.assertEqual(res["original_query"], text)
        self.assertEqual(res["detected_script"], "mixed")
        self.assertEqual(res["detected_language"], "mixed")
        self.assertEqual(res["detection_method"], "multiscript_bengali_latin")
        self.assertTrue(res["is_mixed_language"])

    def test_18_bengali_numbers_and_punctuation(self) -> None:
        text = "গমে প্রথম সেচ ২০-২৫ দিন পর (20-25) দিতে হবে! কী সার দেব?"
        sc = detect_script(text)
        self.assertEqual(sc.primary_script, "bengali")
        self.assertEqual(sc.detected_scripts, ["bengali"])
        res = process_query(text)
        self.assertEqual(res["detected_language"], "bn")
        self.assertFalse(res["is_mixed_language"])

        text_pure_bn = "গমে প্রথম সেচ ২০-২৫ দিন পর দিতে হবে।"
        sc_pure = detect_script(text_pure_bn)
        self.assertEqual(sc_pure.primary_script, "bengali")
        self.assertEqual(sc_pure.detected_scripts, ["bengali"])
        res_pure = process_query(text_pure_bn)
        self.assertEqual(res_pure["detected_language"], "bn")

    def test_19_english_regression(self) -> None:
        text = "When should the first irrigation be applied in wheat?"
        res = process_query(text)
        self.assertEqual(res["detected_script"], "latin")
        self.assertEqual(res["detected_language"], "english")
        self.assertFalse(res["is_mixed_language"])


if __name__ == "__main__":
    unittest.main()
