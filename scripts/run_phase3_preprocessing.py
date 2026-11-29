"""Phase 3 end-to-end preprocessing, deduplication, splitting, and quality analysis pipeline.

Reads data/raw/kcc/kcc_dataset.csv in memory-safe chunks without modifying raw data,
extracts a reproducible stratified working cohort, applies cleaner -> language_detector ->
validator -> deduplicator -> dataset_splitter, saves all required outputs, and generates
quality metrics and visualizations in reports/figures/.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriculture_slm.preprocessing import (
    annotate_language_columns,
    deduplicate_queries,
    split_dataset,
    standardize_kcc_dataframe,
    validate_records,
)


RAW_KCC_PATH = PROJECT_ROOT / "data" / "raw" / "kcc" / "kcc_dataset.csv"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_QP_DIR = PROJECT_ROOT / "data" / "processed" / "query_parser"
EVAL_DIR = PROJECT_ROOT / "evaluation" / "test_sets"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RANDOM_SEED = 42
SIMILARITY_THRESHOLD = 0.90

# Deterministic target quotas per state stratum (total = 25,000 raw records)
# Prioritizes Hindi, Gujarati, and Marathi agricultural belts plus national diversity.
STATE_QUOTAS: dict[str, int] = {
    "UTTAR PRADESH": 4000,
    "MADHYA PRADESH": 3500,
    "BIHAR": 3000,
    "RAJASTHAN": 3000,
    "MAHARASHTRA": 4500,
    "GUJARAT": 4500,
    "__OTHER__": 2500,
}


def stream_audit_and_sample(
    csv_path: Path,
    chunksize: int = 250_000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Stream the raw KCC CSV once to audit full-corpus stats and draw a deterministic sample."""
    import heapq
    import numpy as np

    if not csv_path.exists():
        raise FileNotFoundError(f"Raw KCC file not found: {csv_path}")

    total_rows = 0
    missing_counts: Counter[str] = Counter()
    sector_counts: Counter[str] = Counter()
    state_counts: Counter[str] = Counter()
    script_counts: Counter[str] = Counter()
    numeric_crop = 0
    numeric_cat = 0
    numeric_qtype = 0
    columns: list[str] = []

    # Max-heap (using negated score) per stratum so smallest random keys are retained.
    heaps: dict[str, list[tuple[float, int, dict[str, str]]]] = {k: [] for k in STATE_QUOTAS}
    rng = np.random.default_rng(RANDOM_SEED)

    reader = pd.read_csv(
        csv_path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
        on_bad_lines="warn",
    )

    global_idx = 0
    for chunk_idx, chunk in enumerate(reader):
        if not columns:
            columns = list(chunk.columns)
        n_rows = len(chunk)
        total_rows += n_rows

        for col in chunk.columns:
            missing_counts[col] += int((chunk[col].str.strip() == "").sum())

        states = chunk["StateName"].str.strip()
        sectors = chunk["Sector"].str.strip()
        state_counts.update(states)
        sector_counts.update(sectors)

        numeric_crop += int(chunk["Crop"].str.strip().str.fullmatch(r"\d+").sum())
        numeric_cat += int(chunk["Category"].str.strip().str.fullmatch(r"\d+").sum())
        numeric_qtype += int(chunk["QueryType"].str.strip().str.fullmatch(r"\d+").sum())

        q = chunk["QueryText"].str.strip()
        has_deva = q.str.contains(r"[\u0900-\u097F]", regex=True)
        has_guj = q.str.contains(r"[\u0A80-\u0AFF]", regex=True)
        has_lat = q.str.contains(r"[A-Za-z]", regex=True)
        is_empty = q == ""
        script_counts["empty"] += int(is_empty.sum())
        script_counts["devanagari"] += int((has_deva & ~has_lat).sum())
        script_counts["gujarati"] += int((has_guj & ~has_lat).sum())
        script_counts["latin_only"] += int((has_lat & ~has_deva & ~has_guj).sum())
        script_counts["other_non_empty"] += int((~is_empty & ~has_deva & ~has_guj & ~has_lat).sum())

        # Vectorized deterministic reservoir keys: only materialize top-k candidates per chunk.
        scores = rng.random(n_rows)
        states_upper = states.str.upper().to_numpy()
        target_mask = np.isin(states_upper, [k for k in STATE_QUOTAS if k != "__OTHER__"])

        for bucket, quota in STATE_QUOTAS.items():
            if bucket == "__OTHER__":
                mask = ~target_mask
            else:
                mask = states_upper == bucket
            idx_in_chunk = np.flatnonzero(mask)
            if len(idx_in_chunk) == 0:
                continue

            heap = heaps[bucket]
            cutoff = -heap[0][0] if len(heap) >= quota else 1.0
            cand_scores = scores[idx_in_chunk]
            keep_pos = np.flatnonzero(cand_scores < cutoff)
            if len(keep_pos) == 0:
                continue

            if len(keep_pos) > quota:
                top_local = np.argpartition(cand_scores[keep_pos], quota)[:quota]
                keep_pos = keep_pos[top_local]

            selected_chunk_idx = idx_in_chunk[keep_pos]
            sub_df = chunk.iloc[selected_chunk_idx]
            for local_i, rec in zip(selected_chunk_idx.tolist(), sub_df.to_dict("records")):
                neg_s = -float(scores[local_i])
                row_global_idx = global_idx + local_i
                if len(heap) < quota:
                    heapq.heappush(heap, (neg_s, row_global_idx, rec))
                elif neg_s > heap[0][0]:
                    heapq.heapreplace(heap, (neg_s, row_global_idx, rec))

        global_idx += n_rows
        if (chunk_idx + 1) % 25 == 0:
            print(f"  ...scanned {total_rows:,} rows", flush=True)

    sampled_items: list[tuple[int, dict[str, str]]] = []
    for bucket_heap in heaps.values():
        for _, row_idx, rec in bucket_heap:
            sampled_items.append((row_idx, rec))

    sampled_items.sort(key=lambda item: item[0])
    sample_df = pd.DataFrame([rec for _, rec in sampled_items])
    sample_df["raw_row_index"] = [idx for idx, _ in sampled_items]

    audit_summary = {
        "raw_file": str(csv_path.relative_to(PROJECT_ROOT)),
        "raw_file_bytes": csv_path.stat().st_size,
        "encoding": "utf-8",
        "delimiter": ",",
        "columns": columns,
        "full_corpus_total_rows": total_rows,
        "full_corpus_missing_counts": dict(missing_counts),
        "full_corpus_numeric_codes": {
            "Crop": numeric_crop,
            "Category": numeric_cat,
            "QueryType": numeric_qtype,
        },
        "full_corpus_script_distribution": dict(script_counts),
        "full_corpus_top_sectors": dict(sector_counts.most_common(10)),
        "full_corpus_top_states": dict(state_counts.most_common(10)),
        "working_sample_rows": len(sample_df),
        "working_sample_quotas": STATE_QUOTAS,
    }
    return audit_summary, sample_df


def _render_bar_chart_pillow(
    data: list[tuple[str, int]],
    title: str,
    xlabel: str,
    out_path: Path,
    bar_color: tuple[int, int, int] = (46, 125, 50),
) -> None:
    """Render a crisp horizontal bar chart PNG using Pillow (no matplotlib required)."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1000, max(460, 140 + len(data) * 44)
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("arial.ttf", 22)
        font_label = ImageFont.truetype("arial.ttf", 15)
        font_small = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()
        font_small = ImageFont.load_default()

    draw.text((40, 24), title, fill=(25, 25, 25), font=font_title)
    draw.text((40, 56), xlabel, fill=(90, 90, 90), font=font_small)

    left_margin = 260
    right_margin = 100
    top_margin = 95
    plot_width = width - left_margin - right_margin
    max_val = max((v for _, v in data), default=1) or 1

    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = int(left_margin + frac * plot_width)
        draw.line([(gx, top_margin - 10), (gx, height - 45)], fill=(230, 230, 230), width=1)
        tick_val = int(max_val * frac)
        draw.text((gx - 12, height - 38), f"{tick_val:,}", fill=(110, 110, 110), font=font_small)

    bar_h = 26
    step_y = 40
    for idx, (label, val) in enumerate(data):
        y0 = top_margin + idx * step_y
        y1 = y0 + bar_h
        short_lbl = (label[:28] + "...") if len(label) > 31 else label
        draw.text((32, y0 + 4), short_lbl, fill=(40, 40, 40), font=font_label)

        bar_w = int((val / max_val) * plot_width)
        draw.rectangle([left_margin, y0, left_margin + max(bar_w, 2), y1], fill=bar_color)
        draw.text((left_margin + bar_w + 8, y0 + 4), f"{val:,}", fill=(30, 30, 30), font=font_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def generate_visualizations(
    stats: dict[str, Any],
    dedup_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Create the four Phase 3 quality-analysis charts in reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    lang_counts = dedup_df["language"].value_counts()
    lang_data = [(str(k), int(v)) for k, v in lang_counts.items()]

    crop_counts = dedup_df["crop"].value_counts().head(12)
    crop_data = [(str(k), int(v)) for k, v in crop_counts.items()]

    cat_counts = dedup_df["query_category"].value_counts().head(12)
    cat_data = [(str(k), int(v)) for k, v in cat_counts.items()]

    dup_data = [
        ("Valid Before Dedup", int(stats["valid_records_before_dedup"])),
        ("Exact Duplicates Removed", int(stats["exact_duplicates_removed"])),
        ("Normalized Duplicates Removed", int(stats["normalized_duplicates_removed"])),
        ("Near-Duplicates Removed", int(stats["near_duplicates_removed"])),
        ("Final Deduplicated Records", int(stats["final_deduplicated_records"])),
    ]

    charts = [
        (lang_data, "Language Distribution (Clean Deduplicated KCC Sample)", "Record Count", figures_dir / "language_distribution.png", (33, 150, 243)),
        (crop_data, "Top 12 Crops (Clean Deduplicated KCC Sample)", "Record Count", figures_dir / "crop_distribution.png", (46, 125, 50)),
        (cat_data, "Top 12 Query Categories (Clean Deduplicated KCC Sample)", "Record Count", figures_dir / "category_distribution.png", (245, 124, 0)),
        (dup_data, "Three-Level Duplicate Removal Summary", "Record Count", figures_dir / "duplicate_removal_summary.png", (123, 31, 162)),
    ]

    saved: list[Path] = []
    for data, title, xlabel, path, color in charts:
        _render_bar_chart_pillow(data, title, xlabel, path, bar_color=color)
        saved.append(path)
    return saved


def main() -> int:
    """Execute the full Phase 3 preprocessing pipeline."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_QP_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1/6: Streaming full KCC audit and drawing reproducible working sample...")
    audit_summary, raw_sample_df = stream_audit_and_sample(RAW_KCC_PATH)
    print(f"  Full corpus rows: {audit_summary['full_corpus_total_rows']:,}")
    print(f"  Working sample rows: {len(raw_sample_df):,}")

    print("Step 2/6: Standardizing schema & cleaning text (preserving original_query)...")
    standardized_df = standardize_kcc_dataframe(raw_sample_df, id_prefix="KCC", start_index=0)
    if "raw_row_index" in raw_sample_df.columns:
        standardized_df["raw_row_index"] = raw_sample_df["raw_row_index"].values

    print("Step 3/6: Detecting language and script type...")
    annotated_df = annotate_language_columns(standardized_df)
    inspected_path = INTERIM_DIR / "kcc_inspected.csv"
    annotated_df.to_csv(inspected_path, index=False, encoding="utf-8")

    print("Step 4/6: Validating records & applying agricultural safety flags...")
    valid_df, invalid_df = validate_records(
        annotated_df,
        require_crop=True,
        require_category=True,
        exclude_non_agricultural=True,
    )
    invalid_path = INTERIM_DIR / "invalid_records.csv"
    invalid_df.to_csv(invalid_path, index=False, encoding="utf-8")

    print(f"Step 5/6: Running 3-level deduplication (threshold={SIMILARITY_THRESHOLD})...")
    dedup_df, removed_dup_df, dup_stats = deduplicate_queries(
        valid_df,
        similarity_threshold=SIMILARITY_THRESHOLD,
        enable_near_duplicate=True,
    )
    dedup_path = INTERIM_DIR / "kcc_deduplicated.csv"
    removed_dup_path = INTERIM_DIR / "removed_duplicates.csv"
    dedup_df.to_csv(dedup_path, index=False, encoding="utf-8")
    removed_dup_df.to_csv(removed_dup_path, index=False, encoding="utf-8")

    print("Step 6/6: Splitting into 80/10/10 + separate 100-item evaluation set...")
    train_df, val_df, test_df, eval_100_df, split_warnings = split_dataset(
        dedup_df,
        train_ratio=0.80,
        val_ratio=0.10,
        test_ratio=0.10,
        eval_set_size=100,
        random_seed=RANDOM_SEED,
    )
    train_df.to_csv(PROCESSED_QP_DIR / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(PROCESSED_QP_DIR / "validation.csv", index=False, encoding="utf-8")
    test_df.to_csv(PROCESSED_QP_DIR / "test.csv", index=False, encoding="utf-8")
    eval_100_df.to_csv(EVAL_DIR / "query_parser_eval_100.csv", index=False, encoding="utf-8")

    # Compute exact quality statistics
    invalid_reason_counts = Counter()
    for reason_str in invalid_df["invalid_reason"].fillna("").astype(str):
        for r in reason_str.split(";"):
            if r:
                invalid_reason_counts[r] += 1

    safety_flag_counts = Counter()
    for flag_str in annotated_df["safety_flags"].fillna("").astype(str) if "safety_flags" in annotated_df.columns else []:
        pass
    # Combine safety flags from valid + invalid
    all_flags = list(valid_df["safety_flags"].fillna("").astype(str)) + list(invalid_df["safety_flags"].fillna("").astype(str))
    for flag_str in all_flags:
        for fl in flag_str.split(";"):
            if fl:
                safety_flag_counts[fl] += 1

    empty_removed = sum(
        invalid_reason_counts[k] for k in ("empty_query", "junk_call_noise", "non_lexical_query")
    )
    missing_crop_labels = sum(
        invalid_reason_counts[k] for k in ("missing_crop", "numeric_crop_code", "generic_crop_others")
    )
    missing_cat_labels = sum(
        invalid_reason_counts[k] for k in ("missing_category", "numeric_category_code")
    )

    stats: dict[str, Any] = {
        "full_corpus_audit": audit_summary,
        "working_sample_original_count": len(annotated_df),
        "records_after_cleaning_and_validation": len(valid_df),
        "valid_records_before_dedup": len(valid_df),
        "exact_duplicates_removed": dup_stats["exact_removed"],
        "normalized_duplicates_removed": dup_stats["normalized_removed"],
        "near_duplicates_removed": dup_stats["near_removed"],
        "total_duplicates_removed": len(removed_dup_df),
        "final_deduplicated_records": len(dedup_df),
        "empty_or_junk_queries_flagged_invalid": empty_removed,
        "invalid_records_count": len(invalid_df),
        "invalid_reason_breakdown": dict(invalid_reason_counts),
        "safety_flags_breakdown": dict(safety_flag_counts),
        "missing_or_unusable_crop_labels": missing_crop_labels,
        "missing_or_unusable_category_labels": missing_cat_labels,
        "unique_crops_clean": int(dedup_df["crop"].nunique()),
        "unique_categories_clean": int(dedup_df["query_category"].nunique()),
        "unique_query_types_clean": int(dedup_df["query_type"].nunique()),
        "language_distribution_inspected": annotated_df["language"].value_counts().to_dict(),
        "language_distribution_clean": dedup_df["language"].value_counts().to_dict(),
        "script_distribution_inspected": annotated_df["script_type"].value_counts().to_dict(),
        "script_distribution_clean": dedup_df["script_type"].value_counts().to_dict(),
        "top_15_crops_clean": dedup_df["crop"].value_counts().head(15).to_dict(),
        "top_15_categories_clean": dedup_df["query_category"].value_counts().head(15).to_dict(),
        "split_counts": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
            "eval_100": len(eval_100_df),
        },
        "split_warnings": split_warnings,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "random_seed": RANDOM_SEED,
    }

    stats_path = INTERIM_DIR / "phase3_quality_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    charts = generate_visualizations(stats, dedup_df, FIGURES_DIR)
    print("Generated charts:", [str(c.relative_to(PROJECT_ROOT)) for c in charts])
    print("Saved quality stats to:", stats_path.relative_to(PROJECT_ROOT))
    print("Pipeline summary:")
    print(json.dumps({
        "working_sample_original_count": stats["working_sample_original_count"],
        "invalid_records_count": stats["invalid_records_count"],
        "valid_records_before_dedup": stats["valid_records_before_dedup"],
        "exact_duplicates_removed": stats["exact_duplicates_removed"],
        "normalized_duplicates_removed": stats["normalized_duplicates_removed"],
        "near_duplicates_removed": stats["near_duplicates_removed"],
        "final_deduplicated_records": stats["final_deduplicated_records"],
        "language_distribution_clean": stats["language_distribution_clean"],
        "script_distribution_clean": stats["script_distribution_clean"],
        "split_counts": stats["split_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
