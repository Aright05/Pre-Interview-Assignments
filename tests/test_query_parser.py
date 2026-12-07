"""Comprehensive test suite for Task 1: Farmer Query Understanding and Classification.

Tests:
- Hindi query
- Gujarati query
- Marathi query
- Roman Hindi query
- Roman Gujarati query
- Roman Marathi query
- Mixed-language query
- Missing crop handling
- Unknown category handling
- Spelling mistakes handling
- Empty query handling
- Invalid JSON schema output handling
- Confidence calibration and bounds validation
- Original query preservation
"""

from __future__ import annotations

import json
import unittest

from agriculture_slm.query_parser.crop_extractor import extract_crop
from agriculture_slm.query_parser.entity_extractor import extract_category_and_entity
from agriculture_slm.query_parser.rule_based_parser import RuleBasedQueryParser, parse_query
from agriculture_slm.query_parser.schemas import ConfidenceScores, QueryUnderstandingOutput
from agriculture_slm.query_parser.taxonomy import VALID_CATEGORIES, map_raw_kcc_to_taxonomy


class TestQueryUnderstanding(unittest.TestCase):
    """Test suite for Phase 5 Query Understanding and Classification."""

    def setUp(self) -> None:
        self.parser = RuleBasedQueryParser()

    def test_1_hindi_query(self) -> None:
        raw = "मेरे धान के पत्तों पर भूरे धब्बे क्यों आ रहे हैं?"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.crop, "rice")
        self.assertEqual(out.query_category, "disease")
        self.assertEqual(out.specific_entity, "brown spots")
        self.assertEqual(out.language, "hi")
        self.assertEqual(out.script, "native")
        self.assertGreater(out.confidence.crop, 0.8)
        self.assertGreater(out.confidence.query_category, 0.8)

    def test_2_gujarati_query(self) -> None:
        raw = "કપાસના પાકમાં ઇયળ નિયંત્રણ કેવી રીતે કરવું"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.crop, "cotton")
        self.assertEqual(out.query_category, "pest")
        self.assertEqual(out.language, "gu")
        self.assertEqual(out.script, "native")
        self.assertGreater(out.confidence.crop, 0.8)

    def test_3_marathi_query(self) -> None:
        raw = "गव्हाची पाने पिवळी पडत आहेत काय करावे"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.crop, "wheat")
        self.assertEqual(out.query_category, "disease")
        self.assertEqual(out.specific_entity, "leaf yellowing")
        self.assertEqual(out.language, "mr")
        self.assertEqual(out.script, "native")

    def test_4_roman_hindi_query(self) -> None:
        raw = "gehu ke patte pile ho rhe h kya kru"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.crop, "wheat")
        # In symptom-vs-disease taxonomy, non-pathogen yellowing is advisory/symptom entity
        self.assertIn(out.query_category, ("general_advisory", "disease"))
        self.assertEqual(out.specific_entity, "yellowing leaves")
        self.assertEqual(out.language, "hi")
        self.assertEqual(out.script, "roman")

    def test_5_roman_gujarati_query(self) -> None:
        raw = "gujarat ma kapas na paan pila thay che"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.crop, "cotton")
        self.assertEqual(out.query_category, "disease")
        self.assertEqual(out.language, "gu")
        self.assertEqual(out.script, "roman")

    def test_6_roman_marathi_query(self) -> None:
        raw = "majhya shetatil kanda pikavar karpa rog distoy"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.crop, "onion")
        self.assertEqual(out.query_category, "disease")
        self.assertEqual(out.language, "mr")
        self.assertEqual(out.script, "roman")

    def test_7_mixed_language_query(self) -> None:
        raw = "गेहूं crop ke patte yellow ho rahe hain"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.crop, "wheat")
        self.assertEqual(out.query_category, "disease")
        self.assertEqual(out.script, "mixed")

    def test_8_missing_crop(self) -> None:
        raw = "how to control whitefly in our field?"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertIsNone(out.crop)
        self.assertEqual(out.confidence.crop, 0.0)
        self.assertEqual(out.query_category, "pest")
        self.assertEqual(out.specific_entity, "whitefly")

    def test_9_unknown_category(self) -> None:
        raw = "who is the prime minister of india?"
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)
        self.assertEqual(out.query_category, "unknown")
        self.assertEqual(out.confidence.query_category, 0.0)
        self.assertIsNone(out.crop)
        self.assertIsNone(out.specific_entity)

    def test_10_spelling_mistakes(self) -> None:
        # Common phonetic variations in Roman inputs
        raw = "how to control stem borar in makka"
        out = self.parser.parse(raw)
        self.assertEqual(out.crop, "maize")
        self.assertEqual(out.query_category, "pest")

    def test_11_empty_query(self) -> None:
        raw = ""
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, "")
        self.assertIsNone(out.crop)
        self.assertEqual(out.query_category, "unknown")
        self.assertIsNone(out.specific_entity)
        self.assertEqual(out.confidence.crop, 0.0)
        self.assertEqual(out.confidence.query_category, 0.0)
        self.assertEqual(out.confidence.specific_entity, 0.0)

    def test_12_schema_and_json_serialization(self) -> None:
        raw = "what is the seed rate of wheat?"
        out = self.parser.parse(raw)
        dumped = out.model_dump()
        json_str = out.model_dump_json()

        # Validate against Pydantic schema deserialization
        reconstructed = QueryUnderstandingOutput.model_validate_json(json_str)
        self.assertEqual(reconstructed.crop, "wheat")
        self.assertEqual(reconstructed.query_category, "seed")
        self.assertIn(reconstructed.query_category, VALID_CATEGORIES)

    def test_13_confidence_validation(self) -> None:
        raw = "spray urea in potato"
        out = self.parser.parse(raw)
        self.assertTrue(0.0 <= out.confidence.crop <= 1.0)
        self.assertTrue(0.0 <= out.confidence.query_category <= 1.0)
        self.assertTrue(0.0 <= out.confidence.specific_entity <= 1.0)
        self.assertEqual(out.crop, "potato")
        self.assertEqual(out.query_category, "fertilizer")
        self.assertEqual(out.specific_entity, "urea")

    def test_14_original_query_preservation(self) -> None:
        raw = "   WHEAT KE PATTE PILE HO RAHE HAIN?!   "
        out = self.parser.parse(raw)
        self.assertEqual(out.original_query, raw)

    def test_15_manual_five_regression_queries(self) -> None:
        """Explicit regression tests for the 5 manual evaluation queries."""
        # Query 1
        q1 = "मेरे धान के पत्तों पर भूरे धब्बे क्यों हैं?"
        out1 = self.parser.parse(q1)
        self.assertEqual(out1.crop, "rice")
        self.assertEqual(out1.query_category, "disease")
        self.assertEqual(out1.specific_entity, "brown spots")
        self.assertEqual(out1.language, "hi")
        self.assertEqual(out1.script, "native")

        # Query 2 (Gujarati pest detection with regional insect term)
        q2 = "મારા કપાસના છોડમાં કીડા લાગ્યા છે"
        out2 = self.parser.parse(q2)
        self.assertEqual(out2.crop, "cotton")
        self.assertEqual(out2.query_category, "pest")
        self.assertEqual(out2.specific_entity, "pest insect")
        self.assertEqual(out2.language, "gu")
        self.assertEqual(out2.script, "native")

        # Query 3 (Marathi dative inflection गव्हाला and irrigation)
        q3 = "माझ्या गव्हाला पाणी किती द्यावे?"
        out3 = self.parser.parse(q3)
        self.assertEqual(out3.crop, "wheat")
        self.assertEqual(out3.query_category, "irrigation")
        self.assertEqual(out3.specific_entity, "irrigation schedule")
        self.assertEqual(out3.language, "mr")
        self.assertEqual(out3.script, "native")

        # Query 4 (Roman Hindi crop-health symptom without false disease diagnosis)
        q4 = "Mere tamatar ke patte peele ho rahe hain"
        out4 = self.parser.parse(q4)
        self.assertEqual(out4.crop, "tomato")
        self.assertIn(out4.query_category, ("general_advisory", "unknown"))
        self.assertEqual(out4.specific_entity, "yellowing leaves")
        self.assertEqual(out4.language, "hi")
        self.assertEqual(out4.script, "roman")

        # Query 5 (Roman Mixed pest attack)
        q5 = "Rice crop mein pest attack ho raha hai"
        out5 = self.parser.parse(q5)
        self.assertEqual(out5.crop, "rice")
        self.assertEqual(out5.query_category, "pest")
        self.assertEqual(out5.language, "mixed")
        self.assertEqual(out5.script, "roman")

    def test_16_false_positive_prevention_unrelated_queries(self) -> None:
        """Verify unrelated non-agricultural queries do not trigger false positive crops or categories."""
        # General question with words that could collide like 'rain' or 'money'
        unrelated_1 = "what time does the train arrive in delhi?"
        out1 = self.parser.parse(unrelated_1)
        self.assertIsNone(out1.crop)
        self.assertEqual(out1.query_category, "unknown")
        self.assertEqual(out1.confidence.crop, 0.0)

        unrelated_2 = "bank account balance kaise check karein"
        out2 = self.parser.parse(unrelated_2)
        self.assertIsNone(out2.crop)
        self.assertEqual(out2.query_category, "unknown")

        unrelated_3 = "aaj ka taaja samachar kya hai"
        out3 = self.parser.parse(unrelated_3)
        self.assertIsNone(out3.crop)
        self.assertEqual(out3.query_category, "unknown")


class TestBengaliQueryUnderstanding(unittest.TestCase):
    """Phase 2 test suite for Bengali native-script and mixed rule-based query understanding."""

    def setUp(self) -> None:
        self.parser = RuleBasedQueryParser()

    def test_bn_01_all_ten_crops_identification(self) -> None:
        crop_cases = [
            ("ধানের চাষ", "rice"),
            ("আলুতে সার", "potato"),
            ("গমে সেচ", "wheat"),
            ("টমেটোর পাতা", "tomato"),
            ("পাটের বীজ", "jute"),
            ("ভুট্টার পোকা", "maize"),
            ("সরিষার তেল", "mustard"),
            ("বেগুনে রোগ", "brinjal"),
            ("পেঁয়াজের দাম", "onion"),
            ("আখের ক্ষেত", "sugarcane"),
        ]
        for query, expected_crop in crop_cases:
            out = self.parser.parse(query)
            self.assertEqual(out.crop, expected_crop, f"Failed for: {query}")
            self.assertEqual(out.language, "bn")
            self.assertEqual(out.script, "native")
            self.assertGreater(out.confidence.crop, 0.8)

    def test_bn_02_disease_brown_spots(self) -> None:
        out = self.parser.parse("ধানের পাতায় বাদামী দাগ পড়ছে কেন?")
        self.assertEqual(out.crop, "rice")
        self.assertEqual(out.query_category, "disease")
        self.assertEqual(out.specific_entity, "brown spots")
        self.assertEqual(out.language, "bn")
        self.assertEqual(out.script, "native")

    def test_bn_03_disease_leaf_yellowing(self) -> None:
        out = self.parser.parse("টমেটো গাছের পাতা হলুদ হয়ে যাচ্ছে।")
        self.assertEqual(out.crop, "tomato")
        self.assertEqual(out.query_category, "disease")
        self.assertEqual(out.specific_entity, "leaf yellowing")
        self.assertEqual(out.language, "bn")
        self.assertEqual(out.script, "native")

    def test_bn_04_pest_attack(self) -> None:
        out = self.parser.parse("বেগুন গাছে পোকামাকড়ের আক্রমণ হয়েছে কী করব?")
        self.assertEqual(out.crop, "brinjal")
        self.assertEqual(out.query_category, "pest")
        self.assertEqual(out.specific_entity, "pest insect")
        self.assertEqual(out.language, "bn")

    def test_bn_05_pest_stem_borer(self) -> None:
        out = self.parser.parse("ধানে মাজরা পোকা দমনের উপায় কী?")
        self.assertEqual(out.crop, "rice")
        self.assertEqual(out.query_category, "pest")
        self.assertEqual(out.specific_entity, "stem borer")

    def test_bn_06_fertilizer_application(self) -> None:
        out = self.parser.parse("আলুতে কী সার ব্যবহার করব?")
        self.assertEqual(out.crop, "potato")
        self.assertEqual(out.query_category, "fertilizer")
        self.assertEqual(out.specific_entity, "fertilizer application")
        self.assertEqual(out.language, "bn")

    def test_bn_07_fertilizer_sar_proyog(self) -> None:
        out = self.parser.parse("ভুট্টা চাষে সার প্রয়োগের নিয়ম কী?")
        self.assertEqual(out.crop, "maize")
        self.assertEqual(out.query_category, "fertilizer")
        self.assertEqual(out.specific_entity, "fertilizer application")

    def test_bn_08_irrigation_first_schedule(self) -> None:
        out = self.parser.parse("গমে প্রথম সেচ কখন দিতে হবে?")
        self.assertEqual(out.crop, "wheat")
        self.assertEqual(out.query_category, "irrigation")
        self.assertEqual(out.specific_entity, "irrigation schedule")
        self.assertEqual(out.language, "bn")

    def test_bn_09_seed_sowing_time(self) -> None:
        out = self.parser.parse("সরিষার বীজ বপন করার সঠিক সময় কখন?")
        self.assertEqual(out.crop, "mustard")
        self.assertEqual(out.query_category, "seed")
        self.assertEqual(out.specific_entity, "sowing time")
        self.assertEqual(out.language, "bn")

    def test_bn_10_weed_control(self) -> None:
        out = self.parser.parse("আখের জমিতে আগাছা দমন কীভাবে করব?")
        self.assertEqual(out.crop, "sugarcane")
        self.assertEqual(out.query_category, "weed")
        self.assertEqual(out.specific_entity, "weed control")

    def test_bn_11_soil_testing(self) -> None:
        out = self.parser.parse("ধান চাষের আগে মাটি পরীক্ষা কোথায় করব?")
        self.assertEqual(out.crop, "rice")
        self.assertEqual(out.query_category, "soil")
        self.assertEqual(out.specific_entity, "soil testing")

    def test_bn_12_weather_advisory(self) -> None:
        out = self.parser.parse("আগামীকাল বৃষ্টিপাত ও আবহাওয়া কেমন থাকবে?")
        self.assertIsNone(out.crop)
        self.assertEqual(out.query_category, "weather")
        self.assertEqual(out.specific_entity, "weather advisory")
        self.assertEqual(out.language, "bn")

    def test_bn_13_market_price(self) -> None:
        out = self.parser.parse("আজ পেঁয়াজের বাজার দর কত?")
        self.assertEqual(out.crop, "onion")
        self.assertEqual(out.query_category, "market_price")
        self.assertEqual(out.specific_entity, "market price")

    def test_bn_14_government_scheme(self) -> None:
        out = self.parser.parse("কৃষকদের জন্য কৃষি ভর্তুকি ও সরকারি প্রকল্প কী কী আছে?")
        self.assertIsNone(out.crop)
        self.assertEqual(out.query_category, "government_scheme")
        self.assertEqual(out.specific_entity, "government scheme")

    def test_bn_15_general_advisory(self) -> None:
        out = self.parser.parse("পাট চাষ সম্পর্কে পরামর্শ দিন")
        self.assertEqual(out.crop, "jute")
        self.assertEqual(out.query_category, "general_advisory")
        self.assertEqual(out.specific_entity, "cultivation practices")

    def test_bn_16_unknown_query_and_mixed_bengali_english(self) -> None:
        unknown_out = self.parser.parse("আজকের তাজা খবর কী?")
        self.assertIsNone(unknown_out.crop)
        self.assertEqual(unknown_out.query_category, "unknown")
        self.assertIsNone(unknown_out.specific_entity)
        self.assertEqual(unknown_out.language, "bn")
        self.assertEqual(unknown_out.confidence.crop, 0.0)
        self.assertEqual(unknown_out.confidence.query_category, 0.0)

        mixed_out = self.parser.parse("ভুট্টার stem borer control কীভাবে করব?")
        self.assertEqual(mixed_out.crop, "maize")
        self.assertEqual(mixed_out.query_category, "pest")
        self.assertEqual(mixed_out.specific_entity, "stem borer")
        self.assertEqual(mixed_out.language, "mixed")
        self.assertEqual(mixed_out.script, "mixed")


if __name__ == "__main__":
    unittest.main()
