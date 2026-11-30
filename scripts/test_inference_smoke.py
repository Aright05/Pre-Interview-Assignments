import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_dir = "models/adapters/qwen2.5-0.5b-stage-a"

print("Loading tokenizer and base model...")
tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
)
model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=False)
model.eval()

instruction = (
    "You are an agricultural query understanding assistant. Analyze the farmer's question "
    "and extract the crop, query_category, and specific_entity in valid JSON format. "
    "Categories must be one of: disease, pest, fertilizer, irrigation, weather, soil, seed, "
    "weed, government_scheme, market_price, general_advisory, or unknown. "
    "If information is missing or uncertain, return null or 'unknown'."
)

test_cases = [
    {
        "id": "SMOKE_1_MR_NATIVE",
        "lang": "mr",
        "script": "native",
        "input": "Farmer Query: ऊस लागवडीसाठी योग्य वेळ कोणती?",
        "expected": {"crop": "sugarcane", "query_category": "seed", "specific_entity": "lagvad vel"},
    },
    {
        "id": "SMOKE_2_HI_NATIVE",
        "lang": "hi",
        "script": "native",
        "input": "Farmer Query: टमाटर के पत्ते पीले पड़ रहे हैं क्या दवा डालें?",
        "expected": {"crop": "tomato", "query_category": "general_advisory", "specific_entity": "patte peele"},
    },
    {
        "id": "SMOKE_3_EN_ROMAN",
        "lang": "en",
        "script": "roman",
        "input": "Farmer Query: Asking about top fertilizer management for groundnut",
        "expected": {"crop": "groundnut", "query_category": "fertilizer", "specific_entity": "fertilizer application"},
    },
]

print("\n=== Stage A Adapter Inference Smoke Test Results ===\n")
all_valid_json = True
all_fields_present = True

for tc in test_cases:
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": tc["input"]},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )

    gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    # JSON validation
    is_valid_json = False
    parsed_json = None
    has_required_keys = False
    try:
        parsed_json = json.loads(gen_text)
        is_valid_json = isinstance(parsed_json, dict)
        if is_valid_json:
            has_required_keys = all(k in parsed_json for k in ["crop", "query_category", "specific_entity"])
    except Exception as e:
        is_valid_json = False

    if not is_valid_json:
        all_valid_json = False
    if not has_required_keys:
        all_fields_present = False

    print(f"ID: {tc['id']}")
    print(f"Language: {tc['lang']} | Script: {tc['script']}")
    print(f"Input: {tc['input']}")
    print(f"Raw Generated Output: {gen_text}")
    print(f"Parsed JSON: {parsed_json}")
    print(f"JSON Valid: {is_valid_json}")
    print(f"Expected Fields Present: {has_required_keys}")
    print("-" * 65)

print(f"\nOverall Smoke Test Summary:")
print(f"  All outputs valid JSON: {all_valid_json}")
print(f"  All required fields present: {all_fields_present}")
