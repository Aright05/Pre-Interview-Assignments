import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

csv_path = Path("evaluation/test_sets/query_parser_eval_100.csv")
assert csv_path.exists(), "CSV does not exist!"

rows = []
with open(csv_path, mode="r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = list(reader.fieldnames)
    for r in reader:
        rows.append(r)

print("=== 1. Dataset Inventory ===")
print("File:", csv_path)
print("Total Rows:", len(rows))
print("Total Columns:", len(fieldnames))
print("Column Names:", fieldnames)

print("\n=== 2. Missing Value & Null String Analysis ===")
missing_counts = {col: 0 for col in fieldnames}
empty_counts = {col: 0 for col in fieldnames}
null_string_counts = {col: 0 for col in fieldnames}
null_words = {"none", "null", "nan", "n/a", "unknown"}

for r in rows:
    for col in fieldnames:
        val = r.get(col)
        if val is None:
            missing_counts[col] += 1
        elif str(val).strip() == "":
            empty_counts[col] += 1
        elif str(val).strip().lower() in null_words:
            null_string_counts[col] += 1

for col in fieldnames:
    print(
        f"  {col:<22}: None={missing_counts[col]:<3} Empty={empty_counts[col]:<3} "
        f"NullWords={null_string_counts[col]:<3} ValidNonEmpty={len(rows) - missing_counts[col] - empty_counts[col]}"
    )

print("\n=== 3. Crop Labels ===")
raw_crops = [r.get("crop", "") for r in rows]
stripped_crops = [c.strip() for c in raw_crops]
crop_counter = Counter(stripped_crops)
print(f"Unique crop values ({len(crop_counter)}):")
for crop, count in crop_counter.most_common():
    print(f"  '{crop}': {count}")

# Check formatting/capitalization
print("\nCrop formatting issues:")
lower_to_orig = {}
for c in set(stripped_crops):
    lower_to_orig.setdefault(c.lower(), []).append(c)
inconsistent_crops = {k: v for k, v in lower_to_orig.items() if len(v) > 1}
print(f"  Case inconsistencies in crops: {inconsistent_crops if inconsistent_crops else 'None'}")

print("\n=== 4. Query Category Labels ===")
raw_cats = [r.get("query_category", "") for r in rows]
stripped_cats = [c.strip() for c in raw_cats]
cat_counter = Counter(stripped_cats)
print(f"Unique category values ({len(cat_counter)}):")
for cat, count in cat_counter.most_common():
    print(f"  '{cat}': {count}")

print("\nCategory formatting issues:")
lower_to_orig_cat = {}
for c in set(stripped_cats):
    lower_to_orig_cat.setdefault(c.lower(), []).append(c)
inconsistent_cats = {k: v for k, v in lower_to_orig_cat.items() if len(v) > 1}
print(f"  Case inconsistencies in categories: {inconsistent_cats if inconsistent_cats else 'None'}")

print("\n=== 5. Specific Entity Column Analysis ===")
has_entity_col = any("entity" in c.lower() for c in fieldnames)
print(f"Entity column present: {has_entity_col}")
for col in fieldnames:
    if "entity" in col.lower():
        print(f"Found column: {col}")
        vals = [r.get(col, "") for r in rows]
        print(f"Values in {col}: {Counter(vals)}")

print("\n=== 6. Language and Script Distribution ===")
langs = Counter(r.get("language", "").strip() for r in rows)
scripts = Counter(r.get("script_type", "").strip() for r in rows)
print(f"Language counts (from 'language' column):")
for lang, count in langs.most_common():
    print(f"  '{lang}': {count}")

print(f"\nScript counts (from 'script_type' column):")
for script, count in scripts.most_common():
    print(f"  '{script}': {count}")

print("\nCross-tabulation (Language x Script):")
lang_script = Counter((r.get("language", "").strip(), r.get("script_type", "").strip()) for r in rows)
for (l, s), count in lang_script.most_common():
    print(f"  Language: '{l:<8}' | Script: '{s:<8}' | Count: {count}")

print("\n=== 7. Duplicate Query Analysis within Eval Set ===")
orig_queries = [r.get("original_query", "") for r in rows]
clean_queries = [r.get("cleaned_query", "") for r in rows]

# Exact duplicates
exact_orig_dups = [item for item, count in Counter(orig_queries).items() if count > 1]
exact_clean_dups = [item for item, count in Counter(clean_queries).items() if count > 1]
print(f"Exact duplicates in original_query: {len(exact_orig_dups)} {exact_orig_dups}")
print(f"Exact duplicates in cleaned_query: {len(exact_clean_dups)} {exact_clean_dups}")

# Normalized duplicates
def normalize_text(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^\w\s]", "", t)
    t = re.sub(r"\s+", " ", t)
    return t

norm_orig_queries = [normalize_text(q) for q in orig_queries]
norm_orig_dups = [item for item, count in Counter(norm_orig_queries).items() if count > 1]
print(f"Normalized duplicates in original_query: {len(norm_orig_dups)} {norm_orig_dups}")

print("\n=== 8. Overlap Analysis with SFT v2 Train & Validation Sets ===")
sft_train_path = Path("data/processed/sft_v2/train.jsonl")
sft_val_path = Path("data/processed/sft_v2/validation.jsonl")

sft_train_queries = set()
with open(sft_train_path, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        inp = data.get("input", "")
        # strip standard prefix if present
        raw_q = inp.replace("Farmer Query: ", "").strip().lower()
        sft_train_queries.add(raw_q)
        sft_train_queries.add(normalize_text(raw_q))

sft_val_queries = set()
with open(sft_val_path, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        inp = data.get("input", "")
        raw_q = inp.replace("Farmer Query: ", "").strip().lower()
        sft_val_queries.add(raw_q)
        sft_val_queries.add(normalize_text(raw_q))

train_overlap_orig = []
train_overlap_clean = []
val_overlap_orig = []
val_overlap_clean = []

for r in rows:
    oq = r.get("original_query", "").strip().lower()
    cq = r.get("cleaned_query", "").strip().lower()
    norm_oq = normalize_text(oq)
    norm_cq = normalize_text(cq)

    if oq in sft_train_queries or norm_oq in sft_train_queries:
        train_overlap_orig.append(r["record_id"])
    if cq in sft_train_queries or norm_cq in sft_train_queries:
        train_overlap_clean.append(r["record_id"])

    if oq in sft_val_queries or norm_oq in sft_val_queries:
        val_overlap_orig.append(r["record_id"])
    if cq in sft_val_queries or norm_cq in sft_val_queries:
        val_overlap_clean.append(r["record_id"])

print("\n=== 9. Query Type Mapping and Taxonomy Analysis ===")
from agriculture_slm.query_parser.taxonomy import map_raw_kcc_to_taxonomy
from agriculture_slm.evaluation.query_parser_evaluator import _normalize_target_crop

empty_qtypes = []
mapped_cats = Counter()
norm_crops = Counter()

for r in rows:
    qt = r.get("query_type", "").strip()
    qc = r.get("query_category", "").strip()
    q = r.get("cleaned_query", "").strip()
    c = r.get("crop", "").strip()

    if not qt:
        empty_qtypes.append(r)

    mapped_cat = map_raw_kcc_to_taxonomy(qt, qc, q)
    mapped_cats[mapped_cat] += 1

    norm_crop = _normalize_target_crop(c)
    norm_crops[norm_crop] += 1

print(f"Empty query_type records count: {len(empty_qtypes)}")
for r in empty_qtypes:
    m = map_raw_kcc_to_taxonomy(r.get("query_type", ""), r.get("query_category", ""), r.get("cleaned_query", ""))
    print(f"  ID: {r['record_id']} | Query: {r['cleaned_query'][:40]} | Crop: {r['crop']} -> Mapped Category: {m}")

print(f"\nMapped Taxonomy Categories Distribution (12-class standard):")
for cat, count in mapped_cats.most_common():
    print(f"  '{cat}': {count}")

print(f"\nNormalized Canonical Crops Distribution ({len(norm_crops)} unique):")
for c, count in norm_crops.most_common():
    print(f"  '{c}': {count}")

