"""Unit tests for Phase 3 preprocessing, deduplication, language detection, and splitting."""

from __future__ import annotations

import unittest

import pandas as pd

from agriculture_slm.preprocessing.cleaner import (
    clean_query_text,
    is_empty_or_junk_query,
    standardize_kcc_dataframe,
)
from agriculture_slm.preprocessing.dataset_splitter import (
    split_dataset,
    verify_no_split_leakage,
)
from agriculture_slm.preprocessing.deduplicator import deduplicate_queries
from agriculture_slm.preprocessing.language_detector import (
    detect_language_and_script,
    detect_script_type,
)
from agriculture_slm.preprocessing.validator import validate_records


def test_text_normalization_preserves_original_data() -> None:
    """Verify HTML cleanup, whitespace normalization, and original_query preservation."""
    raw = pd.DataFrame(
        [
            {
                "QueryText": "  <b>WHEAT</b> KI PATTI   PILI HO RAHI HAI-----   ",
                "Crop": "Wheat",
                "Category": "Cereals",
                "QueryType": "Plant Protection",
                "StateName": "UTTAR PRADESH",
                "DistrictName": "LUCKNOW",
                "KccAns": "Consult KVK",
                "Sector": "AGRICULTURE",
            }
        ]
    )
    standardized = standardize_kcc_dataframe(raw)
    assert standardized.loc[0, "original_query"] == "  <b>WHEAT</b> KI PATTI   PILI HO RAHI HAI-----   "
    assert standardized.loc[0, "cleaned_query"] == "WHEAT KI PATTI PILI HO RAHI HAI-"
    assert clean_query_text(None) == ""
    assert is_empty_or_junk_query("CALL DISCONECT")[0] is True
    assert is_empty_or_junk_query("---")[0] is True


def test_exact_and_normalized_duplicate_detection() -> None:
    """Verify Level 1 exact and Level 2 normalized duplicate removal keeps best representative."""
    df = pd.DataFrame(
        [
            {
                "record_id": "KCC_1",
                "cleaned_query": "how to control aphid in mustard",
                "crop": "Mustard",
                "query_category": "Oilseeds",
                "query_type": "",
                "original_answer": "",
            },
            {
                "record_id": "KCC_2",
                "cleaned_query": "how to control aphid in mustard",
                "crop": "Mustard",
                "query_category": "Oilseeds",
                "query_type": "Plant Protection",
                "original_answer": "Recommended KVK spray schedule",
            },
            {
                "record_id": "KCC_3",
                "cleaned_query": "How to control aphid in mustard?!",
                "crop": "Mustard",
                "query_category": "Oilseeds",
                "query_type": "Plant Protection",
                "original_answer": "",
            },
            {
                "record_id": "KCC_4",
                "cleaned_query": "how to control aphid in wheat",
                "crop": "Wheat",
                "query_category": "Cereals",
                "query_type": "Plant Protection",
                "original_answer": "",
            },
        ]
    )
    dedup_df, removed_df, stats = deduplicate_queries(df, similarity_threshold=0.90)
    assert stats["exact_removed"] == 1
    assert stats["normalized_removed"] == 1
    assert len(dedup_df) == 2
    # Higher-quality representative KCC_2 should be retained over KCC_1/KCC_3
    assert set(dedup_df["record_id"]) == {"KCC_2", "KCC_4"}
    assert set(removed_df["removal_level"]) == {"exact", "normalized"}


def test_near_duplicate_detection_respects_crop_and_threshold() -> None:
    """Verify Level 3 near-duplicate merges minor typos within same crop but keeps distinct crops."""
    df = pd.DataFrame(
        [
            {
                "record_id": "KCC_A",
                "cleaned_query": "how to control yellow rust disease in wheat crop",
                "crop": "Wheat",
                "query_category": "Cereals",
                "query_type": "Plant Protection",
                "original_answer": "Check ICAR advisory",
            },
            {
                "record_id": "KCC_B",
                "cleaned_query": "how to control yelow rust disease in wheat crop",
                "crop": "Wheat",
                "query_category": "Cereals",
                "query_type": "Plant Protection",
                "original_answer": "",
            },
            {
                "record_id": "KCC_C",
                "cleaned_query": "how to control yellow rust disease in barley crop",
                "crop": "Barley",
                "query_category": "Cereals",
                "query_type": "Plant Protection",
                "original_answer": "",
            },
        ]
    )
    dedup_df, removed_df, stats = deduplicate_queries(df, similarity_threshold=0.90)
    assert stats["near_removed"] == 1
    assert set(dedup_df["record_id"]) == {"KCC_A", "KCC_C"}
    assert removed_df.loc[0, "removal_level"] == "near_duplicate"


def test_language_and_script_detection() -> None:
    """Verify native, Romanized Indic (not auto-English), mixed, English, and unknown detection."""
    # Native Devanagari Hindi & Marathi
    assert detect_language_and_script("गेहूं की पत्ती पीली हो रही है कैसे ठीक करें") == ("hindi", "native")
    assert detect_language_and_script("कांदा पिकावर करपा रोग फवारणी माहिती पाहिजे आहे") == ("marathi", "native")
    # Native Gujarati
    assert detect_language_and_script("કપાસના પાકમાં ઇયળ નિયંત્રણ કેવી રીતે કરવું") == ("gujarati", "native")
    # Romanized Hindi must NOT be classified as English
    lang_rom_hi, script_rom_hi = detect_language_and_script("gehu ki patti peeli ho rahi hai kya kare")
    assert lang_rom_hi == "hindi"
    assert script_rom_hi == "roman"
    # Mixed Roman-Hindi + English
    lang_mix, script_mix = detect_language_and_script("WHEAT KI PATTI PILI HO RAHI HAI", state_hint="UTTAR PRADESH")
    assert lang_mix == "mixed"
    assert script_mix == "roman"
    # Pure English
    assert detect_language_and_script("how to control whitefly in cotton crop") == ("english", "roman")
    # Unknown / punctuation
    assert detect_script_type("12345 ---") == "unknown"
    assert detect_language_and_script("12345 ---") == ("unknown", "unknown")


def test_validation_flags_missing_numeric_and_safety_exclusions() -> None:
    """Verify missing crop/category, numeric placeholders, and veterinary/financial/banned pesticide flags."""
    df = pd.DataFrame(
        [
            {
                "record_id": "V1",
                "cleaned_query": "how to control aphid in mustard",
                "crop": "Mustard",
                "query_category": "Oilseeds",
                "query_type": "Plant Protection",
                "source_sector": "AGRICULTURE",
                "original_answer": "Consult KVK",
            },
            {
                "record_id": "V2",
                "cleaned_query": "how to control disease in buffalo",
                "crop": "964",
                "query_category": "0",
                "query_type": "Disease Management",
                "source_sector": "ANIMAL HUSBANDRY",
                "original_answer": "",
            },
            {
                "record_id": "V3",
                "cleaned_query": "",
                "crop": "Wheat",
                "query_category": "Cereals",
                "query_type": "Weather",
                "source_sector": "AGRICULTURE",
                "original_answer": "",
            },
            {
                "record_id": "V4",
                "cleaned_query": "pest control in cotton",
                "crop": "Cotton",
                "query_category": "Fiber Crops",
                "query_type": "Plant Protection",
                "source_sector": "AGRICULTURE",
                "original_answer": "Spray endosulphan 35EC",
            },
        ]
    )
    valid_df, invalid_df = validate_records(df)
    assert set(valid_df["record_id"]) == {"V1", "V4"}
    assert "banned_or_restricted_chemical_in_answer" in valid_df.loc[valid_df["record_id"] == "V4", "safety_flags"].iloc[0]
    assert set(invalid_df["record_id"]) == {"V2", "V3"}
    v2_reason = invalid_df.loc[invalid_df["record_id"] == "V2", "invalid_reason"].iloc[0]
    assert "excluded_veterinary_or_animal" in v2_reason
    assert "numeric_crop_code" in v2_reason


def test_dataset_splitting_and_leakage_prevention() -> None:
    """Verify reproducible 80/10/10 splitting, 100-item eval separation, and zero leakage."""
    rows = []
    for i in range(1200):
        lang = ["english", "hindi", "mixed"][i % 3]
        cat = ["Cereals", "Vegetables", "Oilseeds"][i % 3]
        rows.append(
            {
                "record_id": f"R_{i:04d}",
                "cleaned_query": f"unique agricultural query number {i} for crop management",
                "crop": ["Wheat", "Tomato", "Mustard"][i % 3],
                "query_category": cat,
                "language": lang,
                "duplicate_group_id": f"DG_{i:04d}",
            }
        )
    df = pd.DataFrame(rows)
    train_1, val_1, test_1, eval_1, warn_1 = split_dataset(df, eval_set_size=100, random_seed=42)
    train_2, val_2, test_2, eval_2, _ = split_dataset(df, eval_set_size=100, random_seed=42)

    assert not warn_1
    assert len(eval_1) == 100
    assert list(train_1["record_id"]) == list(train_2["record_id"])
    assert list(val_1["record_id"]) == list(val_2["record_id"])
    assert list(test_1["record_id"]) == list(test_2["record_id"])
    assert list(eval_1["record_id"]) == list(eval_2["record_id"])

    verify_no_split_leakage({"train": train_1, "validation": val_1, "test": test_1})
    verify_no_split_leakage({"train": train_1, "validation": val_1, "eval_100": eval_1})

    # Confirm verify_no_split_leakage catches injected duplicate leakage
    leaked_val = pd.concat([val_1, train_1.iloc[[0]]], ignore_index=True)
    with unittest.TestCase().assertRaises(AssertionError):
        verify_no_split_leakage({"train": train_1, "validation": leaked_val})
