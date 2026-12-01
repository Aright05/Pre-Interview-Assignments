---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct
- lora
- transformers
---

# Qwen2.5-0.5B-Instruct Stage A Agriculture Query Understanding LoRA

> **Prototype Warning:** This adapter is a **research and recruitment prototype** developed for an offline agricultural assistant pre-interview assignment. It is **not** an authoritative agricultural advisory system and must not be used as a standalone source for chemical, pest, medical, veterinary, or financial decisions.

---

## 1. Model Summary and Intended Use

This PEFT LoRA adapter (`models/adapters/qwen2.5-0.5b-stage-a/`) fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` for **Task 1: Structured Agricultural Query Understanding**. Given an unstructured farmer question, the model generates a JSON object containing three fields:

- `crop`
- `query_category` (e.g., `disease`, `pest`, `fertilizer`, `irrigation`, `weather`, `soil`, `seed`, `weed`, `government_scheme`, `market_price`, `general_advisory`, or `unknown`)
- `specific_entity`

### Intended Languages & Scope Boundary
- **Intended Languages:** Hindi, Gujarati, Marathi, English, and Romanized/code-mixed Indic queries. Native-script performance is limited and must **not** be overstated.
- **Task 1 Only:** This adapter handles Task 1 structured intent extraction only. **Task 2** (agricultural question answering) is a separate CPU BM25 retrieval and rule-based extractive answer pipeline (`src/agriculture_slm/rag/pipeline.py`), **not** neural SLM generation.
- **Stage B Status:** Stage B generative RAG fine-tuning is **deferred**.

---

## 2. Base Model and Adapter Architecture

| Component | Specification |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen2.5-0.5B-Instruct` (approximately 494M parameters) |
| **Adapter Type** | Stage A LoRA (`peft` v0.22.0, `CAUSAL_LM`) |
| **Precision** | BF16 (`torch.bfloat16`) |
| **LoRA Rank (`r`)** | `8` |
| **LoRA Alpha (`lora_alpha`)** | `16` |
| **LoRA Dropout (`lora_dropout`)** | `0.05` |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| **Trainable Parameters** | **1,081,344** (**0.2184%** of base model) |

---

## 3. Training Details and Verified Metrics

Training metrics recorded in `training_metrics.json` during Stage A full training:

- **Training Steps:** `1,909`
- **Final Training Loss:** `0.1009` (`0.10086398921817182`)
- **Final Evaluation Loss:** `0.07197` (Step `1909`)
- **Hardware:** NVIDIA RTX 3050 Laptop GPU (`6 GB` VRAM)
- **Peak Allocated VRAM:** `1.43 GB` (`1,431.76 MB`)
- **Peak Reserved VRAM:** `3.61 GB` (`3,614.0 MB`)

---

## 4. How to Load the Adapter (PEFT + Transformers)

Load the base model and apply this LoRA adapter using `transformers` and `peft`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_dir = "models/adapters/qwen2.5-0.5b-stage-a"

tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
)
model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=False)
model.eval()
```

### Offline Use Notes
- `adapter_model.safetensors` only stores the LoRA delta weights (`~4.2 MB`), **not** the full `Qwen/Qwen2.5-0.5B-Instruct` base model.
- For offline execution, the base model weights (`Qwen/Qwen2.5-0.5B-Instruct`) must already be downloaded and cached in your local Hugging Face cache.
- Passing `local_files_only=True` ensures `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained` load strictly from local files without making network calls.

---

## 5. Evaluation Results, Limitations, and Risks

### Curated Task 1 Benchmark (`query_parser_eval_100.csv`)
- **Stage A LoRA:** Crop accuracy `63.64%`, Category accuracy `60.87%`, Category Macro F1 `0.6009`
- **Rule Baseline:** Category Macro F1 `0.4136`
- **Base Model (`Qwen2.5-0.5B-Instruct`):** Category Macro F1 `0.2781`

### Inference Smoke Test (`scripts/test_inference_smoke.py`)
- Produced valid JSON with all required keys (`crop`, `query_category`, `specific_entity`) in **3/3** test cases.
- Matched all expected ground-truth field values in only **1/3** cases (the English/Roman-script groundnut query matched; the Marathi and Hindi native-script category/entity predictions did not match expectations).

### Key Evaluation Caveats & Risks
1. **Insufficient Native-Script Coverage:** Benchmark evaluation coverage on native Devanagari (Hindi, Marathi) and Gujarati scripts is insufficient for broad performance claims.
2. **Entity & Baseline Gaps:** Gold `specific_entity` labels are absent from the 100-query benchmark, and 7B-14B open-instruct baselines were not evaluated.
3. **No Direct Agricultural Advice:** This adapter only extracts structured JSON intent fields. It does not retrieve agronomic facts, validate chemical dosages, or verify statutory pesticide registrations.

---

## 6. Licence Note

- The `Qwen/Qwen2.5-0.5B-Instruct` **base model's licence** applies to any use of the base model weights.
- No separate open-source or redistribution licence is declared for this adapter; the adapter's redistribution licence must be confirmed separately.
