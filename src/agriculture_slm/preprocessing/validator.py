"""Validation and agricultural safety flagging for standardized KCC records."""

from __future__ import annotations

import re
from typing import Tuple

import pandas as pd

from agriculture_slm.preprocessing.cleaner import is_empty_or_junk_query


NUMERIC_CODE_RE = re.compile(r"^\d+$")

GENERIC_UNLABELLED_VALUES = {"", "others", "other", "na", "n/a", "null", "none", "unknown"}

NON_AGRICULTURAL_SECTORS = {"animal husbandry", "fisheries", "veterinary"}

VETERINARY_KEYWORDS = (
    "buffalo", "cow", "cattle", "goat", "sheep", "poultry", "broiler",
    "dairy", "milk", "calf", "livestock", "bovine", "teat", "udder",
    "mastitis", "fmd", "foot and mouth", "piggery", "fisheries", "fish pond",
)

FINANCIAL_KEYWORDS = (
    "pm-kisan", "pm kisan", "kisan credit card", "kcc card", "crop loan",
    "bank loan", "loan waiver", "insurance claim", "pmfby", "fasal bima",
    "subsidy amount", "account number", "aadhaar", "kyc", "pension",
)

MEDICAL_KEYWORDS = (
    "human health", "hospital", "doctor", "fever in human", "covid",
    "malaria", "dengue", "medicine for man", "blood pressure",
)

# Banned or severely restricted pesticides in India (flagged in historical KccAns).
BANNED_OR_RESTRICTED_CHEMICALS = (
    "endosulfan", "endosulphan", "monocrotophos", "methyl parathion",
    "methyl demeton", "methyl demetom", "phorate", "carbofuran",
    "phosphamidon", "dichlorvos", "ddt", "aldicarb", "chlordane",
    "heptachlor", "lindane", "trichlorfon", "benomyl", "carbaryl",
    "diazinon", "fenitrothion", "fenthion", "linuron", "methoxy ethyl mercury",
    "sodium cyanide", "thiometon", "tridemorph", "triazophos", "dicofol",
)

PHONE_PII_RE = re.compile(r"(?:\+91[\-\s]?)?\b[6-9]\d{9}\b|\b0\d{2,4}[\-\s]?\d{6,8}\b")


def _detect_safety_flags(row_text: str, sector: str, category: str, query_type: str, answer: str) -> list[str]:
    """Identify domain safety exclusions and answer-side hazards."""
    flags: list[str] = []
    q_low = row_text.lower()
    sec_low = sector.lower()
    cat_low = category.lower()
    qt_low = query_type.lower()
    ans_low = answer.lower()

    if sec_low in NON_AGRICULTURAL_SECTORS or cat_low == "animal" or any(k in q_low for k in VETERINARY_KEYWORDS):
        flags.append("veterinary_or_animal")

    if "government schemes" in qt_low or "credit" in qt_low or any(k in q_low for k in FINANCIAL_KEYWORDS):
        flags.append("financial_or_scheme")

    if any(k in q_low for k in MEDICAL_KEYWORDS):
        flags.append("human_medical")

    if any(chem in ans_low for chem in BANNED_OR_RESTRICTED_CHEMICALS):
        flags.append("banned_or_restricted_chemical_in_answer")

    if PHONE_PII_RE.search(answer) or PHONE_PII_RE.search(row_text):
        flags.append("potential_phone_pii")

    return flags


def validate_records(
    df: pd.DataFrame,
    require_crop: bool = True,
    require_category: bool = True,
    exclude_non_agricultural: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate standardized records and separate valid vs invalid records.

    Does NOT invent missing crop or category labels. Returns (valid_df, invalid_df).
    """
    working = df.copy()
    statuses: list[str] = []
    reasons: list[str] = []
    safety_flag_col: list[str] = []

    for row in working.itertuples(index=False):
        cleaned_query = str(getattr(row, "cleaned_query", "") or "")
        crop = str(getattr(row, "crop", "") or "").strip()
        category = str(getattr(row, "query_category", "") or "").strip()
        query_type = str(getattr(row, "query_type", "") or "").strip()
        sector = str(getattr(row, "source_sector", "") or "").strip()
        answer = str(getattr(row, "original_answer", "") or "").strip()

        flags = _detect_safety_flags(cleaned_query, sector, category, query_type, answer)
        safety_flag_col.append(";".join(flags))

        row_reasons: list[str] = []

        is_empty, empty_reason = is_empty_or_junk_query(cleaned_query)
        if is_empty:
            row_reasons.append(empty_reason)

        if require_crop:
            if not crop:
                row_reasons.append("missing_crop")
            elif NUMERIC_CODE_RE.match(crop):
                row_reasons.append("numeric_crop_code")
            elif crop.lower() in GENERIC_UNLABELLED_VALUES:
                row_reasons.append("generic_crop_others")

        if require_category:
            if not category:
                row_reasons.append("missing_category")
            elif NUMERIC_CODE_RE.match(category):
                row_reasons.append("numeric_category_code")

        if query_type and NUMERIC_CODE_RE.match(query_type):
            row_reasons.append("numeric_query_type_code")

        if exclude_non_agricultural:
            for domain_flag in ("veterinary_or_animal", "financial_or_scheme", "human_medical"):
                if domain_flag in flags:
                    row_reasons.append(f"excluded_{domain_flag}")

        if row_reasons:
            statuses.append("invalid")
            reasons.append(";".join(row_reasons))
        else:
            statuses.append("valid")
            reasons.append("")

    working["safety_flags"] = safety_flag_col
    working["validation_status"] = statuses
    working["invalid_reason"] = reasons

    valid_mask = working["validation_status"] == "valid"
    valid_df = working.loc[valid_mask].copy().reset_index(drop=True)
    invalid_df = working.loc[~valid_mask].copy().reset_index(drop=True)
    return valid_df, invalid_df
