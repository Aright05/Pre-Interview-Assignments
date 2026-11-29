"""Text normalization and schema standardization for raw KCC datasets."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Optional

import pandas as pd


STANDARD_COLUMNS = [
    "record_id",
    "original_query",
    "cleaned_query",
    "crop",
    "query_category",
    "query_type",
    "language",
    "script_type",
    "source_state",
    "source_district",
    "original_answer",
    "duplicate_group_id",
    "validation_status",
]

# Flexible mapping from possible KCC column spellings to canonical source fields.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "query_text": ("QueryText", "query_text", "question", "query", "farmer_query"),
    "crop": ("Crop", "crop", "crop_name"),
    "query_category": ("Category", "query_category", "category"),
    "query_type": ("QueryType", "query_type", "sub_category"),
    "source_state": ("StateName", "state_name", "state", "source_state"),
    "source_district": ("DistrictName", "district_name", "district", "source_district"),
    "original_answer": ("KccAns", "kcc_ans", "answer", "original_answer"),
    "source_sector": ("Sector", "sector"),
    "source_season": ("Season", "season"),
    "source_block": ("BlockName", "block_name"),
    "source_year": ("Year", "year"),
    "source_month": ("Month", "month"),
    "source_day": ("Day", "day"),
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
REPEATED_PUNCT_RE = re.compile(r"([!?.,\-_=*/\\|~])\1{2,}")
MULTISPACE_RE = re.compile(r"\s+")
ONLY_NON_WORD_RE = re.compile(r"^[\W_0-9]+$", re.UNICODE)

JUNK_QUERY_PHRASES = {
    "call disconect",
    "call disconnect",
    "call disconnected",
    "wrong number",
    "blank call",
    "no response",
    "test",
    "testing",
    "na",
    "n/a",
    "nil",
    "none",
    "null",
}


def resolve_column_mapping(columns: list[str]) -> dict[str, Optional[str]]:
    """Map canonical internal field names to actual columns present in a DataFrame."""
    lower_lookup = {col.strip().lower(): col for col in columns}
    resolved: dict[str, Optional[str]] = {}
    for canonical, candidates in COLUMN_ALIASES.items():
        match = None
        for candidate in candidates:
            found = lower_lookup.get(candidate.lower())
            if found is not None:
                match = found
                break
        resolved[canonical] = match
    return resolved


def clean_query_text(text: Any) -> str:
    """Normalize a raw farmer query while preserving language, script, and meaning.

    Steps:
        1. Safely coerce missing/NaN values to an empty string.
        2. Apply Unicode NFC normalization.
        3. Unescape HTML entities and strip HTML tags.
        4. Remove control/zero-width characters and collapse repeated punctuation.
        5. Collapse excess whitespace without altering valid words or scripts.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    raw = str(text)
    normalized = unicodedata.normalize("NFC", raw)
    normalized = html.unescape(normalized)
    normalized = HTML_TAG_RE.sub(" ", normalized)
    normalized = ZERO_WIDTH_RE.sub("", normalized)
    normalized = CONTROL_CHAR_RE.sub(" ", normalized)
    # Collapse noisy repeated punctuation like "-----" or "????" into a single token/space.
    normalized = REPEATED_PUNCT_RE.sub(r"\1", normalized)
    normalized = MULTISPACE_RE.sub(" ", normalized).strip()
    return normalized


def is_empty_or_junk_query(cleaned_text: str) -> tuple[bool, str]:
    """Detect whether a cleaned query is empty, punctuation/digit-only, or call noise."""
    if not cleaned_text or not cleaned_text.strip():
        return True, "empty_query"
    low = cleaned_text.strip().lower()
    if low in JUNK_QUERY_PHRASES:
        return True, "junk_call_noise"
    if ONLY_NON_WORD_RE.match(cleaned_text.strip()):
        return True, "non_lexical_query"
    return False, ""


def clean_label_value(value: Any) -> str:
    """Normalize categorical label text while keeping placeholders visible for validation."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    cleaned = unicodedata.normalize("NFC", str(value))
    cleaned = CONTROL_CHAR_RE.sub(" ", cleaned)
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def standardize_kcc_dataframe(
    df: pd.DataFrame,
    id_prefix: str = "KCC",
    start_index: int = 0,
) -> pd.DataFrame:
    """Convert raw KCC DataFrame columns into the standard internal schema.

    Never overwrites original query text or fabricates missing labels.
    """
    mapping = resolve_column_mapping(list(df.columns))
    if mapping["query_text"] is None:
        raise ValueError(
            f"Could not locate query text column in dataset columns: {list(df.columns)}"
        )

    def _get_series(key: str) -> pd.Series:
        col_name = mapping.get(key)
        if col_name is None:
            return pd.Series([""] * len(df), index=df.index, dtype="object")
        return df[col_name].fillna("").astype(str)

    original_queries = _get_series("query_text")
    cleaned_queries = original_queries.map(clean_query_text)

    if "record_id" in df.columns:
        record_ids = df["record_id"].astype(str)
    else:
        record_ids = pd.Series(
            [f"{id_prefix}_{start_index + i:08d}" for i in range(len(df))],
            index=df.index,
            dtype="object",
        )

    standardized = pd.DataFrame(
        {
            "record_id": record_ids,
            "original_query": original_queries,
            "cleaned_query": cleaned_queries,
            "crop": _get_series("crop").map(clean_label_value),
            "query_category": _get_series("query_category").map(clean_label_value),
            "query_type": _get_series("query_type").map(clean_label_value),
            "language": "unknown",
            "script_type": "unknown",
            "source_state": _get_series("source_state").map(clean_label_value),
            "source_district": _get_series("source_district").map(clean_label_value),
            "original_answer": _get_series("original_answer").map(clean_label_value),
            "duplicate_group_id": "",
            "validation_status": "pending",
            "source_sector": _get_series("source_sector").map(clean_label_value),
            "source_season": _get_series("source_season").map(clean_label_value),
            "source_year": _get_series("source_year").map(clean_label_value),
        },
        index=df.index,
    )
    return standardized
