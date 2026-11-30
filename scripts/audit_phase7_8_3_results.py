import json
from pathlib import Path

res_dir = Path("evaluation/results/phase7_8_2")
rb_path = res_dir / "rule_based_results.json"
base_path = res_dir / "base_model_results.json"
lora_path = res_dir / "lora_model_results.json"
summary_path = res_dir / "three_way_comparison_summary.json"

for p in [rb_path, base_path, lora_path, summary_path]:
    assert p.exists(), f"Missing file: {p}"

with open(rb_path, "r", encoding="utf-8") as f:
    rb_data = json.load(f)
with open(base_path, "r", encoding="utf-8") as f:
    base_data = json.load(f)
with open(lora_path, "r", encoding="utf-8") as f:
    lora_data = json.load(f)
with open(summary_path, "r", encoding="utf-8") as f:
    summary_data = json.load(f)

print("=== 1. Summary vs Detailed Consistency Check ===")
for name, data in [("rule_based", rb_data), ("base_model", base_data), ("lora_model", lora_data)]:
    backend_key = data["backend_name"]
    sum_entry = summary_data["backends"][backend_key]
    det_crop_acc = data["primary_clean_metrics"]["crop_accuracy"]
    det_cat_acc = data["primary_clean_metrics"]["category_accuracy"]
    det_cat_f1 = data["primary_clean_metrics"]["category_macro_f1"]
    det_json_rate = data["operational_metrics"]["json_parse_success_rate"]

    print(f"Backend: {backend_key}")
    print(f"  Crop Acc: Detail={det_crop_acc} vs Summary={sum_entry['crop_accuracy']} (Match: {det_crop_acc == sum_entry['crop_accuracy']})")
    print(f"  Cat Acc:  Detail={det_cat_acc} vs Summary={sum_entry['category_accuracy']} (Match: {det_cat_acc == sum_entry['category_accuracy']})")
    print(f"  Cat F1:   Detail={det_cat_f1} vs Summary={sum_entry['category_macro_f1']} (Match: {det_cat_f1 == sum_entry['category_macro_f1']})")
    print(f"  JSON Rate:Detail={det_json_rate} vs Summary={sum_entry['json_parse_success_rate']} (Match: {det_json_rate == sum_entry['json_parse_success_rate']})")

print("\n=== 2. Evaluation Population Verification ===")
for name, data in [("rule_based", rb_data), ("base_model", base_data), ("lora_model", lora_data)]:
    backend_key = data["backend_name"]
    tot = data["operational_metrics"]["total_queries_evaluated"]
    crop_supp = data["primary_clean_metrics"]["crop_evaluation_support"]
    cat_supp = data["primary_clean_metrics"]["category_evaluation_support"]
    pred_count = len(data["predictions"])
    print(f"{backend_key:<26}: Total={tot}, CropSupport={crop_supp}, CatSupport={cat_supp}, PredCount={pred_count}")

print("\n=== 3. Prediction Record Alignment & ID Integrity ===")
eval_ids = [p["record_id"] for p in rb_data["predictions"]]
base_ids = [p["record_id"] for p in base_data["predictions"]]
lora_ids = [p["record_id"] for p in lora_data["predictions"]]
print("All record IDs identical across backends:", eval_ids == base_ids == lora_ids)
print("Unique IDs count:", len(set(eval_ids)))

print("\n=== 4. JSON Validity & Taxonomy Key Verification ===")
for name, data in [("rule_based", rb_data), ("base_model", base_data), ("lora_model", lora_data)]:
    backend_key = data["backend_name"]
    preds = data["predictions"]
    valid_json_count = sum(1 for p in preds if p["is_valid_json"])
    has_parsed_dict = sum(1 for p in preds if isinstance(p.get("parsed_json"), dict))
    all_keys_count = sum(
        1 for p in preds if isinstance(p.get("parsed_json"), dict) and {"crop", "query_category", "specific_entity"}.issubset(p["parsed_json"].keys())
    )
    categories_predicted = set(p["predicted_category"] for p in preds)
    print(f"{backend_key}:")
    print(f"  Valid JSON: {valid_json_count}/100")
    print(f"  Dict parsed: {has_parsed_dict}/100")
    print(f"  All required keys present: {all_keys_count}/100")
    print(f"  Predicted categories: {sorted(list(categories_predicted))}")

print("\n=== 5. Contaminated Record Analysis (KCC_00009538) ===")
print("Query: 'Ask about fungus problem in cropSuggested:'")
print("Gold Eval Label: crop='cotton', category='disease'")
print("Train Leak Label: crop='okra (BhindiOkraLadysfinger)', category='fertilizer'")
for name, data in [("rule_based", rb_data), ("base_model", base_data), ("lora_model", lora_data)]:
    backend_key = data["backend_name"]
    c_info = data["contaminated_record_analysis"][0]
    print(f"  {backend_key:<26}: PredCrop='{c_info['predicted_crop']}', PredCat='{c_info['predicted_category']}' "
          f"| MatchEvalCrop={c_info['matches_eval_crop']} | MatchEvalCat={c_info['matches_eval_category']} | MatchTrainCat={c_info['matches_train_leak_category']}")

print("\n=== 6. Missing-Intent Slice Analysis (7 records) ===")
for name, data in [("rule_based", rb_data), ("base_model", base_data), ("lora_model", lora_data)]:
    backend_key = data["backend_name"]
    dist = data["missing_intent_slice_analysis"]["predicted_category_distribution"]
    print(f"  {backend_key:<26}: Category distribution on 7 missing-intent records: {dict(dist)}")

print("\n=== 7. Per-Class Category Metrics Comparison ===")
classes = sorted(list(rb_data["primary_clean_metrics"]["category_per_class_report"].keys()))
header = f"{'Category':<18} | {'Supp':<5} | {'Rule-Based (P/R/F1)':<24} | {'Base Model (P/R/F1)':<24} | {'Stage A LoRA (P/R/F1)':<24}"
print(header)
print("-" * len(header))

for c in classes:
    r_rep = rb_data["primary_clean_metrics"]["category_per_class_report"][c]
    b_rep = base_data["primary_clean_metrics"]["category_per_class_report"][c]
    l_rep = lora_data["primary_clean_metrics"]["category_per_class_report"][c]
    supp = r_rep["support"]

    r_str = f"{r_rep['precision']:.2f} / {r_rep['recall']:.2f} / {r_rep['f1']:.2f}"
    b_str = f"{b_rep['precision']:.2f} / {b_rep['recall']:.2f} / {b_rep['f1']:.2f}"
    l_str = f"{l_rep['precision']:.2f} / {l_rep['recall']:.2f} / {l_rep['f1']:.2f}"
    print(f"{c:<18} | {supp:<5} | {r_str:<24} | {b_str:<24} | {l_str:<24}")

print("-" * len(header))
print(f"{'Category Acc':<18} | {'92':<5} | {rb_data['primary_clean_metrics']['category_accuracy']*100:.2f}%{'':<18} | {base_data['primary_clean_metrics']['category_accuracy']*100:.2f}%{'':<18} | {lora_data['primary_clean_metrics']['category_accuracy']*100:.2f}%")
print(f"{'Category Macro-F1':<18} | {'92':<5} | {rb_data['primary_clean_metrics']['category_macro_f1']:.4f}{'':<18} | {base_data['primary_clean_metrics']['category_macro_f1']:.4f}{'':<18} | {lora_data['primary_clean_metrics']['category_macro_f1']:.4f}")
print(f"{'Crop Accuracy':<18} | {'99':<5} | {rb_data['primary_clean_metrics']['crop_accuracy']*100:.2f}%{'':<18} | {base_data['primary_clean_metrics']['crop_accuracy']*100:.2f}%{'':<18} | {lora_data['primary_clean_metrics']['crop_accuracy']*100:.2f}%")

print("\n=== 8. Confusion Matrix Dominant Misclassifications ===")
for name, data in [("Rule-Based", rb_data), ("Base Model", base_data), ("Stage A LoRA", lora_data)]:
    cm = data["primary_clean_metrics"]["category_confusion_matrix"]
    print(f"\nTop Confusions for {name}:")
    misclass = []
    for true_c, preds in cm.items():
        for pred_c, cnt in preds.items():
            if true_c != pred_c and cnt > 0:
                misclass.append((cnt, true_c, pred_c))
    misclass.sort(reverse=True)
    for cnt, tc, pc in misclass[:8]:
        print(f"  {tc} -> {pc}: {cnt} queries")

print("\n=== 10. Taxonomy Adherence & Hallucinated Categories ===")
import sys
sys.path.insert(0, "src")
from agriculture_slm.query_parser.taxonomy import VALID_CATEGORIES

for name, data in [("Rule-Based", rb_data), ("Base Model", base_data), ("Stage A LoRA", lora_data)]:
    preds = data["predictions"]
    out_of_taxonomy = []
    for p in preds:
        pj = p.get("parsed_json", {})
        raw_c = pj.get("query_category", "")
        if str(raw_c).lower() not in VALID_CATEGORIES:
            out_of_taxonomy.append((p["record_id"], p["query_text"][:35], raw_c, p["predicted_category"]))
    print(f"{name}: {len(out_of_taxonomy)} predictions with out-of-taxonomy categories:")
    for rec_id, q_snippet, raw_c, norm_c in out_of_taxonomy:
        print(f"  [{rec_id}] Query: '{q_snippet}' -> Raw Pred: '{raw_c}' (normalized to '{norm_c}')")


