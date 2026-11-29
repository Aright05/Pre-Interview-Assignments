"""Three-level duplicate and near-duplicate detection for KCC queries.

Levels:
    1. Exact duplicate detection (SHA-256 hash on cleaned query + crop).
    2. Normalized-text duplicate detection (SHA-256 hash after punctuation/case stripping).
    3. Near-duplicate detection using blocking + RapidFuzz (when installed) or
       char-trigram TF-IDF cosine + SequenceMatcher lexical verification.
"""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import math
import re
from typing import Tuple

import pandas as pd

try:
    from rapidfuzz import fuzz as _rapidfuzz_fuzz  # type: ignore

    HAS_RAPIDFUZZ = True
except ImportError:
    _rapidfuzz_fuzz = None
    HAS_RAPIDFUZZ = False


PUNCT_STRIP_RE = re.compile(r"[^\w\s]", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Create a punctuation-free, lowercased normalized representation for matching."""
    low = (text or "").lower().strip()
    no_punct = PUNCT_STRIP_RE.sub(" ", low)
    return WHITESPACE_RE.sub(" ", no_punct).strip()


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _quality_score(row: pd.Series) -> tuple:
    """Rank representative record quality (higher is better; record_id tie-breaks)."""
    crop = str(row.get("crop", "") or "").strip()
    cat = str(row.get("query_category", "") or "").strip()
    qtype = str(row.get("query_type", "") or "").strip()
    ans = str(row.get("original_answer", "") or "").strip()
    query = str(row.get("cleaned_query", "") or "").strip()
    rec_id = str(row.get("record_id", "") or "")

    score = 0.0
    if crop and crop.lower() not in {"others", "other"} and not crop.isdigit():
        score += 3.0
    if cat and not cat.isdigit():
        score += 2.0
    if qtype and not qtype.isdigit():
        score += 2.0
    if ans:
        score += 1.0
    score += min(len(query), 200) / 200.0
    # Return tuple where higher score wins, and lexicographically smaller record_id wins ties.
    return (score, rec_id)


def _select_representative(group_df: pd.DataFrame) -> pd.Series:
    """Choose the highest-quality representative record from a duplicate group."""
    best_idx = None
    best_key = None
    for idx, row in group_df.iterrows():
        score, rec_id = _quality_score(row)
        if best_key is None or score > best_key[0] or (score == best_key[0] and rec_id < best_key[1]):
            best_key = (score, rec_id)
            best_idx = idx
    return group_df.loc[best_idx]


def _char_trigrams(text: str) -> dict[str, float]:
    """Build normalized character 3-gram term-frequency vector."""
    padded = f" {text} "
    if len(padded) < 3:
        return {padded: 1.0}
    counts: dict[str, float] = {}
    for i in range(len(padded) - 2):
        gram = padded[i : i + 3]
        counts[gram] = counts.get(gram, 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def _cosine_sparse(v1: dict[str, float], v2: dict[str, float]) -> float:
    """Cosine similarity between two L2-normalized sparse vectors."""
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2.get(key, 0.0) for key, val in v1.items())


def compute_lexical_similarity(norm_a: str, norm_b: str, vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute bounded [0, 1] similarity without relying on semantic similarity alone."""
    if norm_a == norm_b:
        return 1.0
    if not norm_a or not norm_b:
        return 0.0

    # Length ratio guard to skip obvious non-duplicates quickly.
    len_min = min(len(norm_a), len(norm_b))
    len_max = max(len(norm_a), len(norm_b))
    if len_min / len_max < 0.75:
        return 0.0

    cos_sim = _cosine_sparse(vec_a, vec_b)
    if cos_sim < 0.75:
        return cos_sim

    if HAS_RAPIDFUZZ and _rapidfuzz_fuzz is not None:
        rf_sim = _rapidfuzz_fuzz.token_sort_ratio(norm_a, norm_b) / 100.0
        return 0.5 * cos_sim + 0.5 * rf_sim

    seq_sim = SequenceMatcher(None, norm_a, norm_b).ratio()
    return 0.5 * cos_sim + 0.5 * seq_sim


def deduplicate_queries(
    df: pd.DataFrame,
    similarity_threshold: float = 0.90,
    enable_near_duplicate: bool = True,
    max_block_compare: int = 250,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Run 3-level duplicate detection on standardized records.

    Args:
        df: Standardized valid DataFrame containing 'record_id', 'cleaned_query', 'crop'.
        similarity_threshold: Threshold in [0, 1] for Level 3 near-duplicate removal.
        enable_near_duplicate: Whether to execute Level 3 similarity clustering.
        max_block_compare: Maximum candidate window inside a block to avoid O(N^2) blowup.

    Returns:
        deduplicated_df: Representative records with assigned 'duplicate_group_id'.
        removed_df: Audit table of removed duplicates and removal reasons.
        stats: Exact counts for each duplicate removal level.
    """
    if df.empty:
        out = df.copy()
        removed = pd.DataFrame(
            columns=[
                "record_id", "kept_representative_id", "duplicate_group_id",
                "removal_level", "similarity_score", "removal_reason",
                "cleaned_query", "crop",
            ]
        )
        return out, removed, {"exact_removed": 0, "normalized_removed": 0, "near_removed": 0}

    work = df.copy().reset_index(drop=True)
    work["_crop_norm"] = work["crop"].fillna("").astype(str).str.strip().str.lower()
    work["_exact_key"] = (
        work["cleaned_query"].fillna("").astype(str).str.strip()
        + "||"
        + work["_crop_norm"]
    ).map(_sha256)
    work["_norm_text"] = work["cleaned_query"].fillna("").astype(str).map(normalize_for_dedup)
    work["_norm_key"] = (work["_norm_text"] + "||" + work["_crop_norm"]).map(_sha256)

    removed_records: list[dict] = []
    group_counter = 0

    # --- Level 1: Exact duplicates ---
    exact_reps: list[pd.Series] = []
    exact_rep_group: dict[str, str] = {}
    for _, grp in work.groupby("_exact_key", sort=False):
        rep = _select_representative(grp)
        group_counter += 1
        gid = f"DG_{group_counter:06d}"
        rep = rep.copy()
        rep["duplicate_group_id"] = gid
        exact_reps.append(rep)
        exact_rep_group[str(rep["record_id"])] = gid

        rep_id = str(rep["record_id"])
        for _, row in grp.iterrows():
            rid = str(row["record_id"])
            if rid != rep_id:
                removed_records.append(
                    {
                        "record_id": rid,
                        "kept_representative_id": rep_id,
                        "duplicate_group_id": gid,
                        "removal_level": "exact",
                        "similarity_score": 1.0,
                        "removal_reason": "identical_cleaned_query_and_crop_hash",
                        "cleaned_query": row["cleaned_query"],
                        "crop": row["crop"],
                    }
                )

    after_exact = pd.DataFrame(exact_reps).reset_index(drop=True)
    exact_removed = len(work) - len(after_exact)

    # --- Level 2: Normalized-text duplicates ---
    norm_reps: list[pd.Series] = []
    for _, grp in after_exact.groupby("_norm_key", sort=False):
        if len(grp) == 1:
            norm_reps.append(grp.iloc[0])
            continue
        rep = _select_representative(grp)
        gid = str(rep["duplicate_group_id"])
        rep_id = str(rep["record_id"])
        norm_reps.append(rep)
        for _, row in grp.iterrows():
            rid = str(row["record_id"])
            if rid != rep_id:
                removed_records.append(
                    {
                        "record_id": rid,
                        "kept_representative_id": rep_id,
                        "duplicate_group_id": gid,
                        "removal_level": "normalized",
                        "similarity_score": 1.0,
                        "removal_reason": "normalized_text_and_crop_hash_match",
                        "cleaned_query": row["cleaned_query"],
                        "crop": row["crop"],
                    }
                )

    after_norm = pd.DataFrame(norm_reps).reset_index(drop=True)
    normalized_removed = len(after_exact) - len(after_norm)

    # --- Level 3: Blocked near-duplicate detection ---
    near_removed = 0
    if enable_near_duplicate and len(after_norm) > 1:
        # Sort by quality descending so higher-quality records naturally become anchors.
        scores = [_quality_score(row) for _, row in after_norm.iterrows()]
        order = sorted(range(len(after_norm)), key=lambda i: (-scores[i][0], scores[i][1]))

        kept_indices: list[int] = []
        # Block by (crop_norm, token_prefix) and (crop_norm, length_bucket) to avoid O(N^2).
        block_index: dict[tuple[str, str], list[int]] = defaultdict(list)
        trigram_cache: dict[int, dict[str, float]] = {}

        for idx in order:
            row = after_norm.iloc[idx]
            norm_text = str(row["_norm_text"])
            crop_norm = str(row["_crop_norm"])
            tokens = norm_text.split()
            prefix = tokens[0][:4] if tokens else ""
            len_bucket = f"len_{len(norm_text) // 12}"

            cand_keys = [(crop_norm, f"p_{prefix}"), (crop_norm, len_bucket)]
            candidates: list[int] = []
            seen_cands: set[int] = set()
            for bk in cand_keys:
                for c_idx in block_index[bk][-max_block_compare:]:
                    if c_idx not in seen_cands:
                        seen_cands.add(c_idx)
                        candidates.append(c_idx)

            vec_i = trigram_cache.setdefault(idx, _char_trigrams(norm_text))
            matched_rep_idx = None
            matched_sim = 0.0

            for c_idx in candidates:
                cand_row = after_norm.iloc[c_idx]
                vec_c = trigram_cache.setdefault(c_idx, _char_trigrams(str(cand_row["_norm_text"])))
                sim = compute_lexical_similarity(norm_text, str(cand_row["_norm_text"]), vec_i, vec_c)
                if sim >= similarity_threshold:
                    matched_rep_idx = c_idx
                    matched_sim = sim
                    break

            if matched_rep_idx is not None:
                rep_row = after_norm.iloc[matched_rep_idx]
                near_removed += 1
                removed_records.append(
                    {
                        "record_id": str(row["record_id"]),
                        "kept_representative_id": str(rep_row["record_id"]),
                        "duplicate_group_id": str(rep_row["duplicate_group_id"]),
                        "removal_level": "near_duplicate",
                        "similarity_score": round(matched_sim, 4),
                        "removal_reason": f"near_duplicate_similarity>={similarity_threshold:.2f}",
                        "cleaned_query": row["cleaned_query"],
                        "crop": row["crop"],
                    }
                )
            else:
                kept_indices.append(idx)
                for bk in cand_keys:
                    block_index[bk].append(idx)

        deduplicated_df = after_norm.iloc[kept_indices].copy()
    else:
        deduplicated_df = after_norm.copy()

    deduplicated_df = deduplicated_df.drop(
        columns=["_crop_norm", "_exact_key", "_norm_text", "_norm_key"],
        errors="ignore",
    ).reset_index(drop=True)

    removed_df = pd.DataFrame(
        removed_records,
        columns=[
            "record_id", "kept_representative_id", "duplicate_group_id",
            "removal_level", "similarity_score", "removal_reason",
            "cleaned_query", "crop",
        ],
    )
    stats = {
        "exact_removed": exact_removed,
        "normalized_removed": normalized_removed,
        "near_removed": near_removed,
    }
    return deduplicated_df, removed_df, stats
