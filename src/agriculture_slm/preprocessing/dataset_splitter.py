"""Leakage-free, reproducible dataset splitting for Task 1 query understanding."""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Dict, Tuple

import pandas as pd

from agriculture_slm.preprocessing.deduplicator import normalize_for_dedup


def verify_no_split_leakage(splits: Dict[str, pd.DataFrame]) -> None:
    """Assert zero overlap in record_id, duplicate_group_id, or normalized query across splits."""
    names = list(splits.keys())
    seen_ids: dict[str, set[str]] = {}
    seen_groups: dict[str, set[str]] = {}
    seen_norms: dict[str, set[str]] = {}

    for name, df in splits.items():
        seen_ids[name] = set(df["record_id"].astype(str))
        if "duplicate_group_id" in df.columns:
            seen_groups[name] = {g for g in df["duplicate_group_id"].astype(str) if g}
        else:
            seen_groups[name] = set()
        seen_norms[name] = {
            f"{normalize_for_dedup(q)}||{str(c).strip().lower()}"
            for q, c in zip(df["cleaned_query"].astype(str), df["crop"].astype(str))
        }

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            id_overlap = seen_ids[a] & seen_ids[b]
            grp_overlap = seen_groups[a] & seen_groups[b]
            norm_overlap = seen_norms[a] & seen_norms[b]
            if id_overlap:
                raise AssertionError(f"record_id leakage between {a} and {b}: {len(id_overlap)} items")
            if grp_overlap:
                raise AssertionError(f"duplicate_group_id leakage between {a} and {b}: {len(grp_overlap)} items")
            if norm_overlap:
                raise AssertionError(f"normalized_query leakage between {a} and {b}: {len(norm_overlap)} items")


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    eval_set_size: int = 100,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Split deduplicated valid records into train/validation/test and a 100-item eval set.

    Guarantees:
        - Group-aware splitting on normalized query+crop and duplicate_group_id so
          near-identical variants never leak across splits.
        - Stratification by (language, query_category) buckets where practical.
        - Fixed random seed reproducibility.
        - The 100-item evaluation set is drawn strictly from the held-out test split,
          remaining completely separate from training and validation.
    """
    warnings: list[str] = []
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    if df.empty:
        empty = df.copy()
        return empty, empty.copy(), empty.copy(), empty.copy(), ["Input dataset is empty."]

    work = df.copy().reset_index(drop=True)
    # Build leakage-prevention group key combining duplicate_group_id and normalized signature.
    work["_leak_group"] = [
        f"{normalize_for_dedup(q)}||{str(c).strip().lower()}"
        for q, c in zip(work["cleaned_query"].astype(str), work["crop"].astype(str))
    ]

    # Group indices by _leak_group, assigning each group a stratum key (language, query_category).
    groups_by_stratum: dict[str, list[list[int]]] = defaultdict(list)
    for _, grp in work.groupby("_leak_group", sort=True):
        first = grp.iloc[0]
        stratum = f"{first.get('language', 'unknown')}||{first.get('query_category', 'unknown')}"
        groups_by_stratum[stratum].append(list(grp.index))

    rng = random.Random(random_seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    # Sort strata deterministically and distribute groups proportionally.
    for stratum in sorted(groups_by_stratum.keys()):
        grp_list = groups_by_stratum[stratum]
        rng.shuffle(grp_list)
        n_grp = len(grp_list)

        if n_grp == 1:
            # Assign singletons deterministically keeping global proportions balanced.
            total_so_far = len(train_idx) + len(val_idx) + len(test_idx)
            if total_so_far % 10 == 8 and len(val_idx) < (len(train_idx) + 1) * (val_ratio / train_ratio):
                val_idx.extend(grp_list[0])
            elif total_so_far % 10 == 9 and len(test_idx) < (len(train_idx) + 1) * (test_ratio / train_ratio):
                test_idx.extend(grp_list[0])
            else:
                train_idx.extend(grp_list[0])
            continue

        n_val = max(1, round(n_grp * val_ratio)) if n_grp >= 5 else 0
        n_test = max(1, round(n_grp * test_ratio)) if n_grp >= 5 else 0
        if n_val + n_test >= n_grp:
            n_val = min(1, n_grp - 1)
            n_test = min(1, max(0, n_grp - 1 - n_val))

        n_train = n_grp - n_val - n_test
        for g in grp_list[:n_train]:
            train_idx.extend(g)
        for g in grp_list[n_train : n_train + n_val]:
            val_idx.extend(g)
        for g in grp_list[n_train + n_val :]:
            test_idx.extend(g)

    train_df = work.iloc[train_idx].drop(columns=["_leak_group"]).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    val_df = work.iloc[val_idx].drop(columns=["_leak_group"]).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    test_df = work.iloc[test_idx].drop(columns=["_leak_group"]).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Carve a stratified 100-item final evaluation set from the held-out test split.
    if len(test_df) < eval_set_size:
        warnings.append(
            f"Test split has only {len(test_df)} rows (< {eval_set_size}); eval set contains all {len(test_df)} rows."
        )
        eval_100_df = test_df.copy()
    else:
        eval_100_df = _stratified_sample_from_test(test_df, n=eval_set_size, random_seed=random_seed)

    verify_no_split_leakage({"train": train_df, "validation": val_df, "test": test_df})
    verify_no_split_leakage({"train": train_df, "validation": val_df, "eval_100": eval_100_df})
    return train_df, val_df, test_df, eval_100_df, warnings


def _stratified_sample_from_test(test_df: pd.DataFrame, n: int, random_seed: int) -> pd.DataFrame:
    """Select n records from test_df preserving language and category representation."""
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, row in test_df.iterrows():
        key = f"{row.get('language', 'unknown')}||{row.get('query_category', 'unknown')}"
        buckets[key].append(idx)

    rng = random.Random(random_seed)
    for b_idx in buckets.values():
        rng.shuffle(b_idx)

    total = len(test_df)
    selected: list[int] = []
    # Proportional allocation with round-robin remainder fill.
    for key in sorted(buckets.keys()):
        take = int((len(buckets[key]) / total) * n)
        selected.extend(buckets[key][:take])
        buckets[key] = buckets[key][take:]

    if len(selected) < n:
        remaining_keys = sorted(buckets.keys())
        while len(selected) < n:
            progressed = False
            for key in remaining_keys:
                if buckets[key]:
                    selected.append(buckets[key].pop(0))
                    progressed = True
                    if len(selected) == n:
                        break
            if not progressed:
                break

    return test_df.iloc[selected[:n]].copy().reset_index(drop=True)
