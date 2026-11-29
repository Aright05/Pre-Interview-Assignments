"""Read-only inspection script for raw Kisan Call Centre (KCC) CSV datasets.

Usage:
    python scripts/inspect_kcc_dataset.py data/raw/kcc/<filename>.csv
    python scripts/inspect_kcc_dataset.py --dir data/raw/kcc
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KCC_DIR = PROJECT_ROOT / "data" / "raw" / "kcc"

EXPECTED_KCC_COLUMNS = [
    "StateName",
    "DistrictName",
    "BlockName",
    "CreatedOn",
    "Season",
    "Category",
    "Crop",
    "QueryType",
    "Sector",
    "QueryText",
    "KccAns",
]

NON_ADVISORY_KEYWORDS = {
    "veterinary": ("animal", "cattle", "livestock", "dairy", "poultry", "goat", "veterinary"),
    "financial": ("loan", "insurance", "subsidy", "kcc card", "credit", "bank", "pm-kisan"),
    "medical": ("medical", "human health", "hospital", "doctor"),
}


def find_matching_column(columns: list[str], target: str) -> Optional[str]:
    """Find a column matching target case-insensitively."""
    lower_map = {col.strip().lower(): col for col in columns}
    return lower_map.get(target.lower())


def read_csv_safely(csv_path: Path) -> tuple[Optional[pd.DataFrame], str]:
    """Read a CSV file safely without modifying it, trying standard encodings."""
    if not csv_path.exists():
        return None, f"File does not exist: {csv_path}"
    if not csv_path.is_file():
        return None, f"Path is not a file: {csv_path}"
    if csv_path.stat().st_size == 0:
        return None, "File is empty (0 bytes)."

    encodings = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
    last_error = ""
    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=enc, low_memory=False)
            return df, f"Loaded with encoding '{enc}'"
        except pd.errors.EmptyDataError:
            return None, "CSV file contains no parseable columns or rows (EmptyDataError)."
        except pd.errors.ParserError as exc:
            return None, f"CSV file appears corrupted or malformed (ParserError): {exc}"
        except UnicodeDecodeError as exc:
            last_error = str(exc)
        except Exception as exc:
            return None, f"Unexpected read error: {exc}"

    return None, f"Could not decode CSV with encodings {encodings}: {last_error}"


def summarize_non_advisory_flags(df: pd.DataFrame) -> dict[str, int]:
    """Count rows matching non-agricultural domains for downstream exclusion review."""
    text_cols = [
        col
        for candidate in ("Sector", "Category", "QueryType", "QueryText")
        if (col := find_matching_column(list(df.columns), candidate)) is not None
    ]
    if not text_cols:
        return {}

    combined = (
        df[text_cols]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.lower()
    )
    counts: dict[str, int] = {}
    for label, keywords in NON_ADVISORY_KEYWORDS.items():
        pattern = "|".join(keywords)
        counts[label] = int(combined.str.contains(pattern, regex=True).sum())
    return counts


def inspect_csv(csv_path: Path, sample_rows: int = 5) -> int:
    """Inspect a single KCC CSV file and print summary diagnostics."""
    print("=" * 76)
    print(f"Inspecting KCC CSV: {csv_path}")
    print(f"File Size (bytes) : {csv_path.stat().st_size if csv_path.exists() else 0:,}")

    df, status_msg = read_csv_safely(csv_path)
    print(f"Read Status       : {status_msg}")
    if df is None:
        print("[ERROR] Skipping further inspection for empty/corrupted/unreadable file.")
        return 1

    rows, cols = df.shape
    print(f"Dimensions        : {rows:,} rows x {cols} columns")

    if rows == 0:
        print("[WARN] Header loaded, but dataset contains 0 data rows.")

    present_lower = {c.strip().lower() for c in df.columns}
    missing_expected = [c for c in EXPECTED_KCC_COLUMNS if c.lower() not in present_lower]
    print("\n--- Column Names, Data Types, and Missing Values ---")
    missing_counts = df.isna().sum()
    for col in df.columns:
        miss = int(missing_counts[col])
        pct = (miss / rows * 100.0) if rows > 0 else 0.0
        print(f"  - {col:<24} | dtype={str(df[col].dtype):<10} | missing={miss:,} ({pct:.1f}%)")

    if missing_expected:
        print(f"\n[INFO] Expected KCC fields not found: {', '.join(missing_expected)}")
    else:
        print("\n[OK]   All standard expected KCC fields are present.")

    dup_count = int(df.duplicated().sum())
    print(f"\nDuplicate Rows    : {dup_count:,}")

    crop_col = find_matching_column(list(df.columns), "Crop")
    cat_col = find_matching_column(list(df.columns), "Category")
    qtype_col = find_matching_column(list(df.columns), "QueryType")

    print("\n--- Unique Value Counts ---")
    if crop_col:
        print(f"  Unique '{crop_col}' count       : {df[crop_col].nunique(dropna=True):,}")
        top_crops = df[crop_col].dropna().astype(str).value_counts().head(5).to_dict()
        print(f"  Top 5 '{crop_col}' values       : {top_crops}")
    else:
        print("  'Crop' column not detected.")

    if cat_col:
        print(f"  Unique '{cat_col}' count   : {df[cat_col].nunique(dropna=True):,}")
        top_cats = df[cat_col].dropna().astype(str).value_counts().head(5).to_dict()
        print(f"  Top 5 '{cat_col}' values   : {top_cats}")
    else:
        print("  'Category' column not detected.")

    if qtype_col:
        print(f"  Unique '{qtype_col}' count  : {df[qtype_col].nunique(dropna=True):,}")

    flag_counts = summarize_non_advisory_flags(df)
    if flag_counts:
        print("\n--- Safety Flag Preview (Keyword Match Only, Raw Data Unchanged) ---")
        for flag_name, count in flag_counts.items():
            print(f"  Potential {flag_name:<12} rows: {count:,}")

    print(f"\n--- Sample Records (First {min(sample_rows, rows)}) ---")
    if rows > 0:
        with pd.option_context("display.max_columns", 12, "display.width", 120, "display.max_colwidth", 50):
            print(df.head(sample_rows).to_string(index=False))
    else:
        print("  (No rows available to display)")

    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Inspect raw Kisan Call Centre (KCC) CSV files without modifying them."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        help="Path to a KCC CSV file (or directory containing CSV files).",
    )
    parser.add_argument(
        "--dir",
        dest="kcc_dir",
        type=Path,
        default=DEFAULT_KCC_DIR,
        help=f"Directory to scan for CSV files when no file is specified (default: {DEFAULT_KCC_DIR}).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of sample rows to display (default: 5).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for KCC CSV inspection."""
    args = parse_args(argv)

    if args.csv_path is not None:
        target = args.csv_path
        if target.is_dir():
            csv_files = sorted(target.glob("*.csv"))
            if not csv_files:
                print(f"[INFO] No CSV files found in directory: {target}")
                return 1
        else:
            csv_files = [target]
    else:
        if not args.kcc_dir.exists():
            print(f"[ERROR] KCC directory does not exist: {args.kcc_dir}")
            return 1
        csv_files = sorted(args.kcc_dir.glob("*.csv"))
        if not csv_files:
            print(f"[INFO] No CSV files found in {args.kcc_dir}.")
            print("Place official KCC CSV files in data/raw/kcc/ or pass a CSV path as an argument.")
            return 1

    exit_code = 0
    for csv_file in csv_files:
        result = inspect_csv(csv_file, sample_rows=max(1, args.samples))
        if result != 0:
            exit_code = result
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
