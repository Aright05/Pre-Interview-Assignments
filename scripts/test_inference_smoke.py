import json
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "models/adapters/qwen2.5-0.5b-stage-a"

ALLOWED_CATEGORIES = {
    "disease", "pest", "fertilizer", "irrigation", "weather",
    "soil", "seed", "weed", "government_scheme", "market_price",
    "general_advisory", "unknown",
}

print("Loading tokenizer and base model...")
tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_DIR,
    local_files_only=True,
)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
)
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR,
    is_trainable=False,
)
model.eval()

instruction = (
    "You are an agricultural query understanding assistant. Analyze the farmer's question "
    "and extract the crop, query_category, and specific_entity in valid JSON format. "
    "Categories must be one of: disease, pest, fertilizer, irrigation, weather, soil, seed, "
    "weed, government_scheme, market_price, general_advisory, or unknown. "
    "If information is missing or uncertain, return null or 'unknown'."
)

# Unicode escapes prevent PowerShell/source-file encoding corruption.
test_cases = [
    {
        "id": "SMOKE_1_MR_NATIVE",
        "lang": "mr",
        "script": "native",
        "input": (
            "Farmer Query: "
            "\u090a\u0938 \u0932\u093e\u0917\u0935\u0921\u0940\u0938\u093e\u0920\u0940 "
            "\u092f\u094b\u0917\u094d\u092f \u0935\u0947\u0933 \u0915\u094b\u0923\u0924\u0940?"
        ),
        "expected": {
            "crop": "sugarcane",
            "query_category": "seed",
            "specific_entity": "sowing time",
        },
    },
    {
        "id": "SMOKE_2_HI_NATIVE",
        "lang": "hi",
        "script": "native",
        "input": (
            "Farmer Query: "
            "\u091f\u092e\u093e\u091f\u0930 \u0915\u0947 "
            "\u092a\u0924\u094d\u0924\u0947 \u092a\u0940\u0932\u0947 "
            "\u092a\u0921\u093c \u0930\u0939\u0947 \u0939\u0948\u0902 "
            "\u0915\u094d\u092f\u093e \u0926\u0935\u093e \u0921\u093e\u0932\u0947\u0902?"
        ),
        "expected": {
            "crop": "tomato",
            "query_category": "general_advisory",
            "specific_entity": "yellowing leaves",
        },
    },
    {
        "id": "SMOKE_3_EN_ROMAN",
        "lang": "en",
        "script": "roman",
        "input": "Farmer Query: Asking about top fertilizer management for groundnut",
        "expected": {
            "crop": "groundnut",
            "query_category": "fertilizer",
            "specific_entity": "fertilizer application",
        },
    },
]


def normalize(value):
    if value is None:
        return None
    return " ".join(str(value).strip().lower().split())


results = []

print("\n=== Stage A Adapter Inference Smoke Test ===\n")

for tc in test_cases:
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": tc["input"]},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
        )

    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    gen_text = tokenizer.decode(
        gen_tokens,
        skip_special_tokens=True,
    ).strip()

    parsed = None
    valid_json = False
    required_keys_present = False

    try:
        parsed = json.loads(gen_text)
        valid_json = isinstance(parsed, dict)
        if valid_json:
            required_keys_present = all(
                key in parsed
                for key in ("crop", "query_category", "specific_entity")
            )
    except (json.JSONDecodeError, TypeError):
        pass

    category_valid = (
        valid_json
        and required_keys_present
        and normalize(parsed.get("query_category")) in ALLOWED_CATEGORIES
    )

    field_results = {}
    if valid_json and required_keys_present:
        for field, expected_value in tc["expected"].items():
            actual_value = normalize(parsed.get(field))
            expected_normalized = normalize(expected_value)
            field_results[field] = actual_value == expected_normalized
    else:
        field_results = {
            field: False for field in tc["expected"]
        }

    prediction_match = all(field_results.values())
    case_pass = (
        valid_json
        and required_keys_present
        and category_valid
        and prediction_match
    )

    results.append({
        "id": tc["id"],
        "valid_json": valid_json,
        "required_keys": required_keys_present,
        "category_valid": category_valid,
        "field_results": field_results,
        "passed": case_pass,
    })

    print(f"ID: {tc['id']}")
    print(f"Language: {tc['lang']} | Script: {tc['script']}")
    print(f"Input: {tc['input']}")
    print(f"Raw output: {gen_text}")
    print(f"Parsed output: {parsed}")
    print(f"Valid JSON: {valid_json}")
    print(f"Required keys present: {required_keys_present}")
    print(f"Category valid: {category_valid}")

    for field, matched in field_results.items():
        actual = parsed.get(field) if valid_json else None
        print(
            f"  {field}: actual={actual!r}, "
            f"expected={tc['expected'][field]!r}, "
            f"match={matched}"
        )

    print(f"CASE RESULT: {'PASS' if case_pass else 'FAIL'}")
    print("-" * 70)

total = len(results)
passed = sum(item["passed"] for item in results)
valid_json_count = sum(item["valid_json"] for item in results)
valid_structure_count = sum(
    item["valid_json"] and item["required_keys"]
    for item in results
)

print("\n=== FINAL SMOKE TEST SUMMARY ===")
print(f"Cases: {total}")
print(f"Valid JSON: {valid_json_count}/{total}")
print(f"Valid required structure: {valid_structure_count}/{total}")
print(f"Prediction matches: {passed}/{total}")
print(f"Failed cases: {total - passed}/{total}")

if passed == total:
    print("RESULT: PASS")
    sys.exit(0)
else:
    print("RESULT: FAIL — inspect field-level mismatches above.")
    sys.exit(1)
